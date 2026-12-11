//! The distilled FLUX 3 MLX request-memory contract (the shared ladder, sc-26234).
//!
//! | rung | strategy | `flux3_klein` |
//! |---|---|---|
//! | 0 | [`MemoryStrategy::Resident`] | implemented |
//! | 1 | [`MemoryStrategy::StagedResidency`] | **implemented** — the Qwen3-VL tower is loaded, encodes, and is dropped before the DiT + autoencoder load |
//! | 2 | [`MemoryStrategy::BoundedDecode`] | missing — the autoencoder decodes whole (the tiled decode is sc-26241's) |
//! | 3 | [`MemoryStrategy::BoundedAttention`] | missing |
//! | 4 | [`MemoryStrategy::BoundedTransformerResidency`] | missing |
//!
//! # What each declaration is true of
//!
//! * **Rung 1.** [`crate::model::Flux3Klein`] holds a request-scoped [`mlx_gen::Residency`]: a
//!   request whose admitted `GenerationMemory::stage_residency` is set (written by the request
//!   scope this module opens), or any request of a generator loaded `OffloadPolicy::Sequential`,
//!   evicts the warm pair, loads the text encoder, encodes (the conditioning is evaluated inside
//!   the encode), drops the encoder, then loads the DiT and the autoencoder. The staged weight
//!   floor is therefore `max(tower, DiT + autoencoder)`, never the sum.
//! * **Rungs 2–4 are `Missing`, not "not applicable".** The route has an autoencoder, attention
//!   and a block stack, so all three describe real work; none is wired in S1. See
//!   [`DECODE_NOT_ENABLED`], [`ATTENTION_NOT_ENABLED`] and [`TRANSFORMER_WINDOW_NOT_ENABLED`].
//!
//! # Nothing here is a measurement
//!
//! The contract carries the route shape and, for a materialized package, the resident bytes of
//! the components the loaders build — priced from safetensors **headers** at the width each
//! loader materializes them (the DiT at the compute dtype, the Qwen3-VL language tower at bf16,
//! the autoencoder at f32). No activation number is published and this crate registers no
//! [`mlx_gen::gen_core::ActivationMemoryRegistration`]: that carrier is measurement-only, and the
//! epic's terminal campaign owns the anchors.

use std::collections::BTreeSet;
use std::path::Path;

use gen_core_flux3::artifacts::NativeDitStorage;
use gen_core_flux3::quantization::DitFormat;
use gen_core_flux3::{Flux3Config, GenerationResources};
use mlx_gen::asset_facts::{projected_safetensors_bytes, ResidentProjection};
use mlx_gen::gen_core::weightsmeta::{safetensors_path_tensor_headers, SafetensorsTensorHeader};
#[allow(unused_imports)]
use mlx_gen::gen_core::{
    self, ComponentLifetimes, Error as CoreError, LoadShape, MemoryArchitectureFacts,
    MemoryAssetFacts, MemoryBehaviorFixture, MemoryCalibrationIdentity,
    MemoryContractSurfaceSelector, MemoryContractSurfaceSpec, MemoryContractSurfaceTier,
    MemoryFixturePhases, MemoryFixtureRoute, MemoryFormulaKind, MemoryFormulaVariable,
    MemoryNumericTier, MemoryPhase, MemoryProfileFixtures, MemoryProfileGates,
    MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, Precision, ProviderMemoryProfile, Quant,
    ResidentRequestMemory, Result as CoreResult, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePhaseFactsSpec, RouteRecord,
    RouteStagedResidencyMode, RouteStaticActivationWidth, RouteStaticArchitectureFacts,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    StagedWeightSchedule, TransformerComponent,
};
#[cfg(test)]
use mlx_gen::gen_core::{MemoryBehaviorRoute, MemoryMode};
use mlx_gen::LoadSpec;

use crate::model::MODEL_ID;

/// Content fingerprint of the contract. Load shape is a separate typed axis on
/// [`MemoryCalibrationIdentity`], so it is deliberately absent from the string.
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "flux3-klein-mlx-derived-2026-10-15-v1";

/// Why rung 2 is declared `Missing` (applicable, not enabled): the autoencoder's decoder runs
/// whole-image GroupNorm resnets; a bounded decode is the normalization-correct tiled tail the
/// FLUX.2 crate has (sc-19753), not yet ported to this autoencoder (sc-26241).
pub const DECODE_NOT_ENABLED: &str =
    "the FLUX 3 autoencoder decodes the whole image; the normalization-correct tiled decode tail \
     is not ported to it yet (sc-26241)";

/// Why rung 3 is declared `Missing`: the shared MLX kernel's saving is a per-family real-weight
/// measurement this story's lane cannot take, and nothing is wired through `Flux3Dit::forward`.
pub const ATTENTION_NOT_ENABLED: &str =
    "bounded attention is not wired through Flux3Dit::forward: the shared MLX kernel's saving is \
     a per-family real-weight measurement";

/// Why rung 4 is declared `Missing`: the loader materializes and evaluates the whole DiT at load;
/// there is no deferred-materialization load shape and no block-window inference loader.
pub const TRANSFORMER_WINDOW_NOT_ENABLED: &str =
    "the FLUX 3 loader materializes and evaluates the whole DiT at load; there is no \
     deferred-materialization load shape or block-window inference loader";

pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_TILE_EDGE: u32 = 768;
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 = 67_108_864;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;
const FLUX3_TRANSFORMER_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const FLUX3_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

/// Both `EagerMaterialization` and `DeferredMaterialization` are supported (the latter streams
/// DiT blocks through `MlxBlockStack`).
pub(crate) fn refuse_deferred_load_shape(_id: &str, _spec: &LoadSpec) -> CoreResult<()> {
    Ok(())
}

/// Refuse the spec axes that would make a contract describe a load that cannot happen.
fn refuse_unloadable_spec(spec: &LoadSpec) -> CoreResult<()> {
    refuse_deferred_load_shape(MODEL_ID, spec)?;
    match spec.quantize {
        None | Some(Quant::Q4 | Quant::Q8 | Quant::Fp8Rowwise) => Ok(()),
        Some(other) => Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: {} has no MLX FLUX3 kernel; the native MLX tiers are affine q4/q8 \
             converted from the original dense package",
            other.key()
        ))),
    }
}

/// The calibration identity of one tier: a packed MLX affine tier never inherits the dense
/// identity. Weights-free surfaces know only the bit width; a loaded package adds its group.
pub fn tier_fingerprint(base: &str, quant: Option<Quant>, group: Option<u32>) -> String {
    match (quant, group) {
        (None, _) => base.to_owned(),
        (Some(Quant::Fp8Rowwise), _) => format!("{base}-mlx-fp8r"),
        (Some(q), None) => format!("{base}-mlx-affine-{}", q.key()),
        (Some(q), Some(g)) => format!("{base}-mlx-affine-{}-g{g}", q.key()),
    }
}

/// Bytes per element of the DiT's compute dtype.
const fn compute_width(precision: Precision) -> u32 {
    match precision {
        Precision::Bf16 => mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH,
        Precision::Fp32 => mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH,
    }
}

/// Architecture axes of the DiT. With a parsed `config.json` these are the package's own values;
/// weights-free, the one axis the route fixes at compile time is the 16× token size (the request
/// grid every size is validated against). Heads, width and depth live only in the file and are
/// left undeclared rather than guessed.
fn architecture_facts(
    config: Option<&Flux3Config>,
    precision: Precision,
) -> MemoryArchitectureFacts {
    use mlx_gen::architecture_facts as af;
    let dit = config.map(|c| &c.dit);
    MemoryArchitectureFacts {
        attention_heads: dit.and_then(|d| af::axis(d.heads)),
        head_dim: dit.and_then(|d| af::head_dim(d.hidden, d.heads)),
        transformer_blocks: dit.and_then(|d| af::axis(d.depth + d.depth_single)),
        // The DiT's token is the 2×2 patch of the 8× VAE latent.
        patch_size: af::axis(2u32),
        latent_channels: dit.and_then(|d| af::axis(d.image_in_channels)),
        vae_spatial_scale: af::axis(8u32),
        vae_temporal_scale: None,
        activation_dtype_width: Some(compute_width(precision)),
        attention_score_budget_elements: None,
    }
}

const FLUX3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::ConditioningTokenCount,
];

const FLUX3_DISTILLED_CALIBRATION_PINS: &[(&str, &str)] = &[
    ("bf16", MEMORY_CALIBRATION_FINGERPRINT),
    ("fp8r", "flux3-klein-mlx-derived-2026-10-15-v1-mlx-fp8r"),
];

const FLUX3_BASE_CALIBRATION_PINS: &[(&str, &str)] = &[
    ("bf16", "flux3-klein-base-mlx-cfg-source-v1"),
    ("fp8r", "flux3-klein-base-mlx-cfg-source-v1-mlx-fp8r"),
];

pub(crate) fn flux3_memory_contract_spec(distilled: bool) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MlxMetal {
            // Unified memory: a released phase returns to the wired-residency budget.
            bounded_wired_residency: true,
            // Deferred materialization streams blocks lazily through `MlxBlockStack`.
            lazy_or_mmap_materialization: true,
            // The conditioning is evaluated inside the encode and every Euler step ends in an
            // `eval`, so a phase drop frees what it names.
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: &[DECODE_OVERLAP],
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: &[ATTENTION_CHUNK_SIZE],
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: FLUX3_TRANSFORMER_WINDOW_SIZES,
            components: FLUX3_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FLUX3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: true,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: if distilled {
                RouteCalibrationSource::Template {
                    template: "flux3-klein-mlx-derived-2026-10-15-v1-mlx-affine-{tier}",
                    route_label: "klein",
                    pins: FLUX3_DISTILLED_CALIBRATION_PINS,
                }
            } else {
                RouteCalibrationSource::Template {
                    template: "flux3-klein-base-mlx-cfg-source-v1-mlx-affine-{tier}",
                    route_label: "klein-base",
                    pins: FLUX3_BASE_CALIBRATION_PINS,
                }
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::StaticDynamicWidth {
            facts: RouteStaticArchitectureFacts {
                attention_heads: None,
                head_dim: None,
                transformer_blocks: None,
                patch_size: mlx_gen::architecture_facts::axis(2u32),
                latent_channels: None,
                vae_spatial_scale: mlx_gen::architecture_facts::axis(8u32),
                vae_temporal_scale: None,
                activation_dtype_width: Some(compute_width(Precision::Bf16)),
            },
            width: RouteStaticActivationWidth::FromSpecPrecision {
                bf16: compute_width(Precision::Bf16),
                fp32: compute_width(Precision::Fp32),
            },
        },
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::ThreeStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: None,
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
            allow_pid_when_clean_base: false,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: true,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

fn route_for_provider(provider_id: &str) -> CoreResult<RouteRecord> {
    if provider_id == MODEL_ID {
        Ok(crate::model::route())
    } else if provider_id == gen_core::flux3::BASE_MODEL_ID {
        Ok(crate::model::route_base())
    } else {
        Err(CoreError::Unsupported(format!(
            "{provider_id}: not the FLUX 3 MLX memory provider"
        )))
    }
}

pub(crate) fn validate_load(provider_id: &str, spec: &LoadSpec) -> CoreResult<()> {
    let _ = route_for_provider(provider_id)?;
    refuse_unloadable_spec(spec)
}

/// Declaration-equivalent contract with no asset facts — the registry conformance surface.
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let route = route_for_provider(provider_id)?;
    refuse_unloadable_spec(spec)?;
    if !spec.adapters.is_empty() {
        return Err(CoreError::Unsupported(
            "flux3: adapters require the real package config for identity/rank admission".into(),
        ));
    }

    route.weights_free_memory_contract(spec)
}

/// The executable contract for a real load: the declaration plus the resident bytes of what the
/// loaders build, read from the resources `spec` names.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    let _ = route_for_provider(provider_id)?;
    refuse_unloadable_spec(spec)?;
    let package_dir = match &spec.weights {
        gen_core::WeightsSource::Dir(dir) => dir.clone(),
        gen_core::WeightsSource::File(file) => {
            return Err(CoreError::Msg(format!(
                "{provider_id}: the weights resource must be the package directory, not {}",
                file.display()
            )))
        }
    };
    // The same header authority as the loader, before any component is priced.
    let (config, _) =
        crate::model::resolve_package(&package_dir, provider_id, spec.quantize, spec.precision)?;
    let resources = GenerationResources::from_spec(spec, &config, provider_id)?;
    generation_contract(spec, &resources, &config)
}

fn runtime_facts_from(
    spec: &LoadSpec,
    resources: &GenerationResources,
    config: &Flux3Config,
) -> CoreResult<(bool, RouteMemoryRuntimeFacts)> {
    let distilled = config.dit.flow_map;
    let base_calibration = if distilled {
        MEMORY_CALIBRATION_FINGERPRINT
    } else {
        "flux3-klein-base-mlx-cfg-source-v1"
    };
    for adapter in &spec.adapters {
        gen_core_flux3::adapters::inspect(adapter, &config.dit)?;
    }

    let storage = NativeDitStorage::from_package(&resources.package_dir)?;
    let selection = storage.source_selection(spec.quantize);
    storage.validate_selection(selection, spec.precision)?;
    let group = match storage {
        NativeDitStorage::MlxAffine { group_size, .. } => Some(group_size),
        _ => None,
    };
    let (transformer, encoded) = native_dit_bytes(
        &resources.dit_weights(),
        spec.precision,
        storage,
        &config.dit,
    )?;
    let calibration = if encoded && storage == NativeDitStorage::Publisher(DitFormat::Dense) {
        None
    } else {
        Some(MemoryCalibrationIdentity::new(
            tier_fingerprint(base_calibration, selection, group),
            spec.load_shape,
        ))
    };
    let conditioning = text_encoder_bytes(&resources.text_encoder_dir)?;
    let decoder = autoencoder_bytes(&resources.autoencoder_file)?;
    let base_bytes = conditioning
        .checked_add(transformer)
        .and_then(|b| b.checked_add(decoder))
        .ok_or_else(|| CoreError::Msg(format!("{MODEL_ID}: base component byte sum overflow")))?;

    let mut overlay_bytes = 0_u64;
    let mut resident_components = Vec::new();
    if let Some(dir) = gen_core_flux3::pup::UpsamplePackage::component_dir(spec)? {
        gen_core_flux3::pup::UpsamplePackage::check(&dir)?;
        let llm_spec = gen_core::core_llm::LoadSpec::dense(dir.to_string_lossy().into_owned());
        let load_bound = mlx_llm::load_memory_required_bytes(&llm_spec).map_err(|e| {
            CoreError::Unsupported(format!(
                "{MODEL_ID}: cannot account for prompt_upsampler at {}: {e}",
                dir.display()
            ))
        })?;
        let (bytes, residency) = upsampler_charge(load_bound, spec.offload_policy)?;
        if bytes == 0 {
            return Err(CoreError::Unsupported(
                "flux3: prompt_upsampler has no accountable weights; provision a complete package"
                    .into(),
            ));
        }
        overlay_bytes = overlay_bytes
            .checked_add(bytes)
            .ok_or_else(|| CoreError::Unsupported("flux3: overlay byte sum overflow".into()))?;
        resident_components.push(gen_core::MemoryResidentComponent {
            id: gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            kind: gen_core::MemoryComponentKind::PromptUpsampler,
            resident_bytes: bytes,
            bounded_by: None,
            residency,
        });
    }
    let mut adapter_bytes = 0u64;
    for adapter in &spec.adapters {
        for header in safetensors_path_tensor_headers(&adapter.path)? {
            // Source F32 plus one compute-dtype preparation: a source-derived upper bound,
            // not a measured peak. Each admitted tensor is charged once per loaded adapter.
            adapter_bytes = adapter_bytes
                .checked_add(header.materialized_bytes(8)?)
                .ok_or_else(|| CoreError::Unsupported("flux3: adapter byte sum overflow".into()))?;
        }
    }
    if adapter_bytes > 0 {
        overlay_bytes = overlay_bytes
            .checked_add(adapter_bytes)
            .ok_or_else(|| CoreError::Unsupported("flux3: overlay byte sum overflow".into()))?;
        resident_components.push(gen_core::MemoryResidentComponent {
            id: "lora_adapters".into(),
            kind: gen_core::MemoryComponentKind::AdapterStack,
            resident_bytes: adapter_bytes,
            bounded_by: None,
            residency: gen_core::MemoryComponentResidency::WholeRender,
        });
    }
    Ok((
        distilled,
        RouteMemoryRuntimeFacts {
            asset_facts: MemoryAssetFacts {
                base_bytes,
                conditioning_bytes: conditioning,
                transformer_bytes: transformer,
                decoder_bytes: decoder,
                overlay_bytes,
            },
            resident_components,
            replace_resident_components: true,
            include_overlay_variable: None,
            calibration_override: Some(calibration),
            streamable_override: None,
            phase_facts_override: None,
            architecture_facts_override: Some(architecture_facts(Some(config), spec.precision)),
            resolved_quant_override: None,
        },
    ))
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let package_dir = match &spec.weights {
        gen_core::WeightsSource::Dir(dir) => dir.clone(),
        gen_core::WeightsSource::File(file) => {
            return Err(CoreError::Msg(format!(
                "{provider_id}: the weights resource must be the package directory, not {}",
                file.display()
            )))
        }
    };
    let (config, _) =
        crate::model::resolve_package(&package_dir, provider_id, spec.quantize, spec.precision)?;
    let resources = GenerationResources::from_spec(spec, &config, provider_id)?;
    let (_, facts) = runtime_facts_from(spec, &resources, &config)?;
    Ok(facts)
}

/// The contract for already-resolved resources (what [`crate::model::load`] holds).
pub(crate) fn generation_contract(
    spec: &LoadSpec,
    resources: &GenerationResources,
    config: &Flux3Config,
) -> CoreResult<MemoryProviderContract> {
    refuse_unloadable_spec(spec)?;
    let (distilled, runtime) = runtime_facts_from(spec, resources, config)?;
    let route = if distilled {
        crate::model::route()
    } else {
        crate::model::route_base()
    };
    route.derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        runtime,
    )
}

/// What the PUP slot actually holds per load policy. `Sequential` always takes the exclusive
/// path: `load_bounded` (prefix cache 0), fenced and dropped before the text encoder loads, so
/// the bare load bound is consumed in conditioning with nothing retained. `Resident` keeps the
/// default `load` warm, whose cross-request prefix cache reserves its default budget on top of
/// the weights; the header-only load bound does not include that budget, so it is added here.
pub(crate) fn upsampler_charge(
    load_bound: u64,
    policy: gen_core::OffloadPolicy,
) -> CoreResult<(u64, gen_core::MemoryComponentResidency)> {
    Ok(match policy {
        gen_core::OffloadPolicy::Resident => (
            load_bound
                .checked_add(gen_core::core_llm::defaults::MLX.prefix_cache_bytes)
                .ok_or_else(|| CoreError::Unsupported("flux3: prompt_upsampler byte overflow".into()))?,
            gen_core::MemoryComponentResidency::WholeRender,
        ),
        gen_core::OffloadPolicy::Sequential => (
            load_bound,
            gen_core::MemoryComponentResidency::PrecomputedThenEvicted {
                precomputed_in: gen_core::MemoryPhase::Conditioning,
                retained_bytes: 0,
                evidence: "mlx_gen_flux3::model::tests::actual_generator_lazy_pup_bypass_and_exclusive_ownership_are_honest; \
                           gen_core_flux3::phase_resource::tests::exclusive_work_fences_and_really_drops_before_the_next_phase"
                    .into(),
            },
        ),
    })
}

/// Charge the optional VLM exactly once, separate from the base encoder. It does NOT estimate
/// upsampling activations or its KV cache: the LLM admits those at request time.
#[cfg(test)]
fn account_upsampler(
    contract: &mut MemoryProviderContract,
    bytes: u64,
    residency: gen_core::MemoryComponentResidency,
) -> CoreResult<()> {
    if bytes == 0 {
        return Err(CoreError::Unsupported(
            "flux3: prompt_upsampler has no accountable weights; provision a complete package"
                .into(),
        ));
    }
    contract.asset_facts.overlay_bytes = bytes;
    contract.formula = MemoryFormulaKind::ComponentPhaseEnvelope {
        phases: contract.lifecycle.phases.clone(),
        variables: vec![
            MemoryFormulaVariable::AssetBytes,
            MemoryFormulaVariable::PixelCount,
            MemoryFormulaVariable::ConditioningTokenCount,
            MemoryFormulaVariable::OverlayBytes,
        ],
        resident_components: vec![gen_core::MemoryResidentComponent {
            id: gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            kind: gen_core::MemoryComponentKind::PromptUpsampler,
            resident_bytes: bytes,
            bounded_by: None,
            residency,
        }],
    };
    Ok(())
}

/// Resident bytes of the DiT as [`crate::model::load_dit`] holds it, priced from the file's
/// headers by [`dense_dit_projection`].
#[cfg(test)]
fn dit_bytes(weights: &Path, precision: Precision) -> CoreResult<u64> {
    projected_safetensors_bytes(weights, dense_dit_projection(precision))
}

/// What [`crate::model::load_dit`] retains of one dense DiT tensor: every tensor of rank two or
/// more cast to the compute dtype; vectors (the q/k norm scales) at f32 — `Loader::f32`
/// materializes them at f32 whatever the file stores. The released packages ship them bf16, so
/// pricing them as stored would undercharge `2 × (3 × depth + depth_single) × head_dim × 2`
/// bytes (22,016 on both released checkpoints). Twin of the Candle pricing.
fn dense_dit_projection(
    precision: Precision,
) -> impl Fn(&SafetensorsTensorHeader) -> ResidentProjection {
    let cast = match precision {
        Precision::Bf16 => ResidentProjection::Bfloat16,
        Precision::Fp32 => ResidentProjection::Float32,
    };
    move |header| {
        if header.shape.len() >= 2 {
            cast
        } else {
            ResidentProjection::Float32
        }
    }
}

/// What `load_dit_with_storage` retains of one tensor of a packed MLX affine DiT: packed `u32`
/// codes at their exact stored bytes, everything else (their scales/biases, every other matrix,
/// the f32 norm scales) exactly as [`dense_dit_projection`].
fn native_dit_projection(
    precision: Precision,
    targets: &BTreeSet<String>,
) -> impl Fn(&SafetensorsTensorHeader) -> ResidentProjection + '_ {
    let dense = dense_dit_projection(precision);
    move |header| {
        if targets.contains(&header.name) {
            ResidentProjection::Stored
        } else {
            dense(header)
        }
    }
}

/// Resident DiT bytes for the declared storage, as `load_dit_with_storage` holds it, priced by
/// [`native_dit_projection`]. MLX affine is W4/8A16: `quantized_matmul` reads the compute input
/// directly and writes the same output a dense GEMM does, so it adds no packed transient.
fn native_dit_bytes(
    weights: &Path,
    precision: Precision,
    storage: NativeDitStorage,
    cfg: &gen_core_flux3::DitConfig,
) -> CoreResult<(u64, bool)> {
    let targets = storage.packed_targets(cfg)?;
    mlx_gen::asset_facts::projected_source_bytes(
        weights,
        native_dit_projection(precision, &targets),
    )
}

/// Resident bytes of the autoencoder as [`crate::model::load_autoencoder`] holds it: f32.
fn autoencoder_bytes(weights: &Path) -> CoreResult<u64> {
    projected_safetensors_bytes(weights, |_| ResidentProjection::Float32)
}

/// Resident bytes of the text encoder as [`crate::text_encoder::Flux3TextEncoder::load`] builds
/// it: the shared decoder reads the language tower (`model.language_model.*`) and, when the head
/// is untied, its output head. Eligible source-native matrices keep their projection operands;
/// other floating weights use the decoder's bf16 compute precision. The vision tower
/// rides along on disk and is materialized by nothing on this route.
fn text_encoder_bytes(dir: &Path) -> CoreResult<u64> {
    let untied_head = !mlx_llm::ModelConfig::from_dir(dir)
        .map_err(|e| CoreError::Msg(format!("{MODEL_ID}: reading the text encoder config: {e}")))?
        .tie_word_embeddings;
    let shards = crate::text_encoder::weight_shards(dir)?;
    mlx_gen::asset_facts::projected_shards_bytes(&shards, |header| {
        if crate::text_encoder::is_text_tower_tensor(&header.name, untied_head) {
            ResidentProjection::Bfloat16
        } else {
            ResidentProjection::Omit
        }
    })
}

/// The provider safety check: the shared handshake (calibration identity, loaded tier,
/// selection, budget), then the route's own gate. It can reject, never swap in a different
/// strategy or tier.
pub fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

/// The FLUX 3 MLX memory profile (sc-27307): the requested tier, the still-image reference-route
/// gate, and one staged text-to-image fixture per implemented optimized rung.
fn resolved_tier(
    spec: &LoadSpec,
    _contract: &MemoryProviderContract,
) -> CoreResult<MemoryNumericTier> {
    let quant = match &spec.weights {
        gen_core::WeightsSource::Dir(path) if path.join(gen_core_flux3::CONFIG_FILE).is_file() => {
            let storage = NativeDitStorage::from_package(path)?;
            let selected = storage.source_selection(spec.quantize);
            storage.validate_selection(selected, spec.precision)?;
            selected
        }
        _ => spec.quantize,
    };
    Ok(MemoryNumericTier {
        precision: spec.precision,
        quant,
        component_precision_floors: &[],
    })
}

const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(resolved_tier),
    gates: MemoryProfileGates::within(route_gate),
    fixtures: MemoryProfileFixtures::routes(&[
        MemoryFixtureRoute::TEXT_TO_IMAGE.with_phases(MemoryFixturePhases::Always)
    ])
    .implemented_only(),
    ..ProviderMemoryProfile::STANDARD
};

fn route_gate(
    _contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> CoreResult<()> {
    gen_core_flux3::references::validate_memory_route(
        &context.mode,
        context.geometry.reference_count,
    )?;
    if context.use_pid {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: there is no PiD decoder on this route"
        )));
    }
    if context.geometry.frames > 1 {
        return Err(CoreError::Unsupported(format!(
            "{MODEL_ID}: a still-image route cannot admit {} frames",
            context.geometry.frames
        )));
    }
    Ok(())
}

/// One provider-owned valid context per implemented optimized rung (staged residency).
pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<MemoryBehaviorFixture>> {
    gen_core::standard_registered_valid_fixture(&MEMORY_PROFILE, spec, contract, strategy)
}

pub(crate) fn component_lifetimes(provider_id: &str) -> CoreResult<ComponentLifetimes> {
    let residency = if provider_id == gen_core::flux3::BASE_MODEL_ID {
        crate::model::route_base().structure.residency
    } else {
        crate::model::route().structure.residency
    };
    Ok(ComponentLifetimes::from_residency_surface(&residency))
}

fn prepare_execution_with_cleanup(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let provider_id = if contract.provider_id == gen_core::flux3::BASE_MODEL_ID {
        gen_core::flux3::BASE_MODEL_ID
    } else {
        MODEL_ID
    };
    let lifetimes = component_lifetimes(provider_id)?;
    let blocks = contract.architecture_facts.transformer_blocks.unwrap_or(20) as usize;
    let reference_plan = gen_core_flux3::references::ReferenceExecutionPlan::with_resources(
        context.geometry,
        context.reference_resources.clone(),
    );
    let reference_plan_norm = reference_plan.clone();
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety_check(spec, contract, context),
        cleanup,
        provider_id,
        contract,
        context,
        move |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(blocks)?
                .with_request_normalizer(move |request| {
                    let _ = reference_plan_norm.validate_request_and_normalize(request)?;
                    Ok(())
                })
                .with_request_validator(move |request| {
                    let _ = reference_plan.validate_admitted_request(request)?;
                    Ok(())
                }))
        },
    )
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Flux3MemoryOptions {
    pub(crate) decode_tiling: Option<mlx_gen::tiling::TilingConfig>,
    pub(crate) attn_budget: Option<u64>,
    pub(crate) stream_window_size: Option<usize>,
}

pub(crate) fn resolve_request_memory_options(
    id: &str,
    req: &gen_core::GenerationRequest,
    has_adapters: bool,
) -> CoreResult<Flux3MemoryOptions> {
    let Some(memory) = req.memory else {
        return Ok(Flux3MemoryOptions::default());
    };
    let decode_tiling = if memory.tile_vae_decode {
        let edge = memory.decode_tile_edge.unwrap_or(DECODE_TILE_EDGE);
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        if !DECODE_TILE_EDGES.contains(&edge) || overlap != DECODE_OVERLAP {
            return Err(CoreError::Unsupported(format!(
                "{id}: decode tile geometry ({edge}, {overlap}) is outside published domain"
            )));
        }
        Some(mlx_gen::tiling::TilingConfig::spatial_only(
            edge as i32,
            overlap as i32,
        ))
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(CoreError::Unsupported(format!(
            "{id}: decode tile parameters require tile_vae_decode=true"
        )));
    } else {
        None
    };
    let attn_budget = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.unwrap_or(ATTENTION_CHUNK_SIZE);
        if chunk != ATTENTION_CHUNK_SIZE {
            return Err(CoreError::Unsupported(format!(
                "{id}: unsupported attention_chunk_size={chunk}; expected {ATTENTION_CHUNK_SIZE}"
            )));
        }
        Some(u64::from(chunk))
    } else if memory.attention_chunk_size.is_some() {
        return Err(CoreError::Unsupported(format!(
            "{id}: attention_chunk_size requires chunk_attention=true"
        )));
    } else {
        None
    };
    let stream_window_size = if memory.stream_transformer_blocks {
        if !memory.stage_residency {
            return Err(CoreError::Unsupported(format!(
                "{id}: stream_transformer_blocks requires stage_residency=true"
            )));
        }
        if has_adapters {
            return Err(CoreError::Unsupported(format!(
                "{id}: transformer block streaming does not support runtime adapters"
            )));
        }
        let window = memory
            .transformer_window_size
            .unwrap_or(TRANSFORMER_WINDOW_SIZE);
        if window != TRANSFORMER_WINDOW_SIZE {
            return Err(CoreError::Unsupported(format!(
                "{id}: unsupported transformer_window_size={window}; expected {TRANSFORMER_WINDOW_SIZE}"
            )));
        }
        if let Some(component) = memory.transformer_window_component {
            if component != TransformerComponent::Dit {
                return Err(CoreError::Unsupported(format!(
                    "{id}: unsupported transformer_window_component={component:?}; expected Dit"
                )));
            }
        }
        Some(window as usize)
    } else if memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(CoreError::Unsupported(format!(
            "{id}: transformer window parameters require stream_transformer_blocks=true"
        )));
    } else {
        None
    };
    Ok(Flux3MemoryOptions {
        decode_tiling,
        attn_budget,
        stream_window_size,
    })
}

pub(crate) fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

/// The regulatory surface derived from [`crate::model::route()`].
#[cfg(test)]
pub fn memory_contract_surface_specs() -> Vec<MemoryContractSurfaceSpec> {
    crate::model::route()
        .memory_contract_surface_specs()
        .expect("flux3 route memory_contract_surface_specs")
}

/// PRE-FIT reference workspace of one request on the package `spec` names, through the shared
/// formula ([`gen_core_flux3::reference_workspace`]) at this backend's compute width.
fn reference_workspace_for(
    provider_id: &str,
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    refuse_unloadable_spec(spec)?;
    let inputs = gen_core_flux3::reference_workspace::ReferenceWorkspaceInputs::from_spec(
        spec,
        provider_id,
        u64::from(compute_width(spec.precision)),
    )?;
    gen_core_flux3::reference_workspace::reference_workspace_bytes(&inputs, Some(facts))
}

/// `flux3_klein`'s pre-fit reference pricer.
pub fn reference_workspace_bytes(
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    reference_workspace_for(MODEL_ID, spec, facts)
}

/// `flux3_klein_base`'s pre-fit reference pricer (references occupy both CFG rows).
pub fn base_reference_workspace_bytes(
    spec: &LoadSpec,
    facts: &gen_core::MemoryReferenceResourceFacts,
) -> CoreResult<u64> {
    reference_workspace_for(gen_core::flux3::BASE_MODEL_ID, spec, facts)
}

pub const REFERENCE_WORKSPACE_REGISTRATION: gen_core::ReferenceWorkspaceRegistration =
    gen_core::ReferenceWorkspaceRegistration {
        provider_id: MODEL_ID,
        reference_workspace_bytes,
    };

pub const BASE_REFERENCE_WORKSPACE_REGISTRATION: gen_core::ReferenceWorkspaceRegistration =
    gen_core::ReferenceWorkspaceRegistration {
        provider_id: gen_core::flux3::BASE_MODEL_ID,
        reference_workspace_bytes: base_reference_workspace_bytes,
    };

/// The pre-load contract and admission check of `flux3_klein`.
pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: MODEL_ID,
    contract: |spec| memory_strategy_contract(MODEL_ID, spec),
    safety_check,
};

pub const BASE_MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: gen_core::flux3::BASE_MODEL_ID,
    contract: |spec| memory_strategy_contract(gen_core::flux3::BASE_MODEL_ID, spec),
    safety_check,
};

pub const MEMORY_EXECUTION_REGISTRATION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };

pub const BASE_MEMORY_EXECUTION_REGISTRATION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: gen_core::flux3::BASE_MODEL_ID,
        valid_fixtures: registered_valid_fixture,
        prepare_execution: registered_prepare_execution,
    };

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::{Quant, WeightsSource};

    /// A spec no loader could open: the weights-free surface.
    #[test]
    fn base_identity_and_adapter_overlay_are_distinct_and_counted_once() {
        let empty = sentinel();
        let distilled = weights_free_memory_strategy_contract(MODEL_ID, &empty).unwrap();
        let base =
            weights_free_memory_strategy_contract(gen_core::flux3::BASE_MODEL_ID, &empty).unwrap();
        assert_ne!(base.provider_id, distilled.provider_id);
        assert_ne!(base.calibration, distilled.calibration);
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        // The real base fixture, resolved from its headers — never the distilled package with
        // `flow_map` hand-flipped. It ships only config + DiT, so the distilled package's
        // encoder and autoencoder ride in as components.
        let mut spec = LoadSpec::new(WeightsSource::Dir(fixture.join("tiny-base-snapshot")));
        spec.components.insert(
            gen_core_flux3::TEXT_ENCODER_COMPONENT.into(),
            WeightsSource::Dir(fixture.join("tiny-snapshot/text_encoder")),
        );
        spec.components.insert(
            gen_core_flux3::AUTOENCODER_COMPONENT.into(),
            WeightsSource::File(fixture.join("tiny-snapshot/ae.safetensors")),
        );
        let config =
            gen_core_flux3::resolve_checkpoint(&fixture.join("tiny-base-snapshot")).unwrap();
        assert!(!config.dit.flow_map);
        let resources =
            GenerationResources::from_spec(&spec, &config, gen_core::flux3::BASE_MODEL_ID).unwrap();
        let plain = generation_contract(&spec, &resources, &config).unwrap();
        // The registered entry point resolves the same package to the same contract on the base
        // route, and refuses the distilled route for it.
        let registered = memory_strategy_contract(gen_core::flux3::BASE_MODEL_ID, &spec).unwrap();
        assert_eq!(registered.provider_id, gen_core::flux3::BASE_MODEL_ID);
        assert_eq!(registered.asset_facts, plain.asset_facts);
        // Exercise the EARLY resolver directly: a later from_spec route check must not
        // rescue this test if resolve_package stops validating the route before component work.
        // Mutation: removing resolve_package's validate_route makes this return Ok.
        match crate::model::resolve_package(
            &fixture.join("tiny-base-snapshot"),
            MODEL_ID,
            spec.quantize,
            spec.precision,
        ) {
            Err(CoreError::Unsupported(message)) => {
                assert!(message.contains("flow_map"), "{message}")
            }
            other => panic!("the early wrong-route resolver must refuse, got {other:?}"),
        }
        match memory_strategy_contract(MODEL_ID, &spec) {
            Err(CoreError::Unsupported(message)) => {
                assert!(message.contains("flow_map"), "{message}")
            }
            other => panic!("wrong-route contract must retain the typed refusal, got {other:?}"),
        }
        spec.adapters.push(gen_core::AdapterSpec::new(
            fixture.join("flux3_base_lora.safetensors"),
            0.4,
            gen_core::AdapterKind::Lora,
        ));
        let adapted = generation_contract(&spec, &resources, &config).unwrap();
        assert!(adapted.asset_facts.overlay_bytes > 0);
        assert_eq!(adapted.asset_facts.base_bytes, plain.asset_facts.base_bytes);
        for contract in [&plain, &adapted] {
            let variables = match &contract.formula {
                MemoryFormulaKind::PhaseEnvelope { variables, .. }
                | MemoryFormulaKind::ComponentPhaseEnvelope { variables, .. } => variables.clone(),
                other => panic!("unexpected formula {other:?}"),
            };
            assert!(
                !variables.contains(&MemoryFormulaVariable::BatchCount),
                "CFG x2 is fixed, not a batch axis"
            );
        }
        spec.components.insert(
            gen_core_flux3::pup::UPSAMPLER_COMPONENT.into(),
            WeightsSource::Dir(fixture.join("tiny-pup-snapshot")),
        );
        let both = generation_contract(&spec, &resources, &config).unwrap();
        spec.adapters.clear();
        let pup = generation_contract(&spec, &resources, &config).unwrap();
        assert_eq!(
            both.asset_facts.overlay_bytes,
            adapted.asset_facts.overlay_bytes + pup.asset_facts.overlay_bytes
        );
        let MemoryFormulaKind::ComponentPhaseEnvelope {
            resident_components,
            ..
        } = both.formula
        else {
            panic!("component envelope required")
        };
        assert_eq!(resident_components.len(), 2);
        assert_eq!(
            resident_components
                .iter()
                .filter(|c| c.kind == gen_core::MemoryComponentKind::AdapterStack)
                .count(),
            1
        );
        assert_eq!(
            resident_components
                .iter()
                .filter(|c| c.kind == gen_core::MemoryComponentKind::PromptUpsampler)
                .count(),
            1
        );
    }

    fn sentinel() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/flux3-not-on-disk".into()))
    }

    /// The released packages' own `config.json` bodies (pinned snapshots of
    /// `flux-3-image-klein-base` and `flux-3-image-klein`): the SAME `model` label, and the base
    /// config carries no `dit.flow_map` at all.
    const REAL_BASE_CONFIG: &str = r#"{"format_version":1,"model":"flux-3-image-klein","quantization":null,"torch_dtype":"bfloat16","dit":{"hidden":3072,"heads":24,"depth":5,"depth_single":28,"mlp_ratio":3.0,"axes_dim":[32,32,32,32],"theta":10000,"in_channels":{"image":128,"image_cond":128,"text":20480},"out_modes":["image"],"vec_in_dim":null,"image_rope_scale":0.5},"text_encoder":{"path":"text_encoder","tokenizer":"text_encoder","layers":[4,8,12,16,20,24,28,32],"pad_multiple":80,"max_tokens":8192,"dtype":"bfloat16"},"vae":{"path":"ae.safetensors","dtype":"float32"},"sampler":{"steps":50,"guidance":3.5,"alpha":6.93,"size":[1024,1024]}}"#;
    const REAL_DISTILLED_CONFIG: &str = r#"{"format_version":1,"model":"flux-3-image-klein","quantization":null,"torch_dtype":"bfloat16","dit":{"hidden":3072,"heads":24,"depth":5,"depth_single":28,"mlp_ratio":3.0,"axes_dim":[32,32,32,32],"theta":10000,"in_channels":{"image":128,"image_cond":128,"text":20480},"out_modes":["image"],"vec_in_dim":null,"image_rope_scale":0.5,"flow_map":true},"text_encoder":{"path":"text_encoder","tokenizer":"text_encoder","layers":[4,8,12,16,20,24,28,32],"pad_multiple":80,"max_tokens":8192,"dtype":"bfloat16"},"vae":{"path":"ae.safetensors","dtype":"float32"},"sampler":{"steps":16,"guidance":null,"alpha":6.93,"size":[1024,1024]}}"#;

    /// Header records of the inventory `storage` declares for `cfg`, at their stored bytes —
    /// for the dense publisher format exactly the released `model.safetensors` inventory
    /// (names, BF16 dtypes, shapes). No file and no tensor payload is read.
    fn declared_headers(
        storage: NativeDitStorage,
        cfg: &gen_core_flux3::DitConfig,
    ) -> Vec<SafetensorsTensorHeader> {
        storage
            .expected_tensors(cfg)
            .unwrap()
            .into_iter()
            .map(|(name, spec)| SafetensorsTensorHeader {
                data_bytes: (spec.shape.iter().product::<usize>() * spec.dtype.size()) as u64,
                name,
                dtype: spec.dtype,
                shape: spec.shape,
            })
            .collect()
    }

    /// Pure planning: the real config bodies bind to their catalog route by id, not label, and
    /// plan the same geometry; the base body (no `flow_map`) never binds the distilled route by
    /// default, and the explicit distilled flag refuses the base route.
    #[test]
    fn real_config_bodies_plan_by_catalog_route_not_label() {
        let base_meta = gen_core_flux3::Flux3MetadataConfig::parse(REAL_BASE_CONFIG).unwrap();
        let distilled_meta =
            gen_core_flux3::Flux3MetadataConfig::parse(REAL_DISTILLED_CONFIG).unwrap();
        assert_eq!(base_meta.model, distilled_meta.model);
        assert_eq!(base_meta.dit.flow_map, None, "absent stays unresolved");
        assert_eq!(distilled_meta.dit.flow_map, Some(true));
        let base = base_meta.for_model(gen_core::flux3::BASE_MODEL_ID).unwrap();
        let distilled = distilled_meta.for_model(MODEL_ID).unwrap();
        assert!(!base.dit.flow_map && distilled.dit.flow_map);
        assert_eq!(base.sampler.guidance, Some(3.5));
        assert_eq!(distilled.sampler.guidance, None);
        assert!(distilled_meta
            .for_model(gen_core::flux3::BASE_MODEL_ID)
            .is_err());
        base.validate_route(gen_core::flux3::BASE_MODEL_ID).unwrap();
        assert!(base.validate_route(MODEL_ID).is_err());
        assert!(distilled
            .validate_route(gen_core::flux3::BASE_MODEL_ID)
            .is_err());
        // Identical architecture facts: the two routes differ only by the target-time embedder.
        assert_eq!(
            architecture_facts(Some(&base), Precision::Bf16),
            architecture_facts(Some(&distilled), Precision::Bf16)
        );
    }

    /// The DiT is priced at what the loader HOLDS: matrices at the compute width, the 86 bf16
    /// `[128]` q/k norm scales of either released checkpoint at f32 (`Loader::f32`), never as
    /// stored — on the dense publisher inventory and on a packed MLX affine one alike.
    ///
    /// *Mutation that reds this:* pricing rank-1 tensors `ResidentProjection::Stored` in
    /// [`dense_dit_projection`] (the pre-fix undercharge of exactly 22,016 bytes).
    #[test]
    fn dit_pricing_charges_norm_scales_at_f32_on_both_real_inventories() {
        const NORM_SCALES: usize = 2 * (3 * 5 + 28);
        const UNDERCHARGE: u64 = (NORM_SCALES * 128 * 2) as u64;
        assert_eq!(UNDERCHARGE, 22_016);
        let as_stored_vectors = |precision: Precision| {
            let dense = dense_dit_projection(precision);
            move |header: &SafetensorsTensorHeader| {
                if header.shape.len() >= 2 {
                    dense(header)
                } else {
                    ResidentProjection::Stored
                }
            }
        };
        for (body, id, real_tensor_count, ref_time_bytes) in [
            (REAL_BASE_CONFIG, gen_core::flux3::BASE_MODEL_ID, 357, 0u64),
            // `ref_time_in.{in_layer [3072, 256], out_layer [3072, 3072]}`, the only difference.
            (
                REAL_DISTILLED_CONFIG,
                MODEL_ID,
                359,
                (3072 * 256 + 3072 * 3072) as u64,
            ),
        ] {
            let cfg = gen_core_flux3::Flux3MetadataConfig::parse(body)
                .unwrap()
                .for_model(id)
                .unwrap()
                .dit;
            let dense = declared_headers(NativeDitStorage::Publisher(DitFormat::Dense), &cfg);
            assert_eq!(
                dense.len(),
                real_tensor_count,
                "{id}: the released inventory"
            );
            let vectors: Vec<_> = dense.iter().filter(|h| h.shape.len() < 2).collect();
            assert_eq!(vectors.len(), NORM_SCALES, "{id}");
            assert!(vectors.iter().all(|h| h.shape == [128]
                && h.dtype == gen_core::weightsmeta::Dtype::BF16
                && (h.name.ends_with(".norm.query_norm.scale")
                    || h.name.ends_with(".norm.key_norm.scale"))));
            let matrix_elements: u64 = dense
                .iter()
                .filter(|h| h.shape.len() >= 2)
                .map(|h| h.element_count().unwrap())
                .sum();
            let scale_bytes = (NORM_SCALES * 128 * 4) as u64;
            for (precision, width) in [(Precision::Bf16, 2u64), (Precision::Fp32, 4)] {
                let priced = mlx_gen::asset_facts::projected_tensor_headers_bytes(
                    &dense,
                    dense_dit_projection(precision),
                )
                .unwrap();
                assert_eq!(
                    priced,
                    matrix_elements * width + scale_bytes,
                    "{id} {precision:?}"
                );
                let stored = mlx_gen::asset_facts::projected_tensor_headers_bytes(
                    &dense,
                    as_stored_vectors(precision),
                )
                .unwrap();
                assert_eq!(priced - stored, UNDERCHARGE, "{id} {precision:?}");
            }
            for storage in [
                NativeDitStorage::MlxAffine {
                    bits: 4,
                    group_size: 64,
                },
                NativeDitStorage::MlxAffine {
                    bits: 8,
                    group_size: 128,
                },
            ] {
                let packed = declared_headers(storage, &cfg);
                let targets = storage.packed_targets(&cfg).unwrap();
                assert!(!targets.is_empty());
                let priced = mlx_gen::asset_facts::projected_tensor_headers_bytes(
                    &packed,
                    native_dit_projection(Precision::Bf16, &targets),
                )
                .unwrap();
                let stored = mlx_gen::asset_facts::projected_tensor_headers_bytes(&packed, |h| {
                    if h.shape.len() < 2 {
                        ResidentProjection::Stored
                    } else {
                        native_dit_projection(Precision::Bf16, &targets)(h)
                    }
                })
                .unwrap();
                assert_eq!(priced - stored, UNDERCHARGE, "{id} {storage:?}");
                // Packed codes stay at their exact stored bytes.
                let codes: u64 = packed
                    .iter()
                    .filter(|h| targets.contains(&h.name))
                    .map(|h| h.data_bytes)
                    .sum();
                let rest = mlx_gen::asset_facts::projected_tensor_headers_bytes(
                    &packed
                        .iter()
                        .filter(|h| !targets.contains(&h.name))
                        .cloned()
                        .collect::<Vec<_>>(),
                    dense_dit_projection(Precision::Bf16),
                )
                .unwrap();
                assert_eq!(priced, codes + rest, "{id} {storage:?}");
            }
            let base_cfg = gen_core_flux3::Flux3MetadataConfig::parse(REAL_BASE_CONFIG)
                .unwrap()
                .for_model(gen_core::flux3::BASE_MODEL_ID)
                .unwrap()
                .dit;
            let base_dense =
                declared_headers(NativeDitStorage::Publisher(DitFormat::Dense), &base_cfg);
            let price = |headers: &[SafetensorsTensorHeader]| {
                mlx_gen::asset_facts::projected_tensor_headers_bytes(
                    headers,
                    dense_dit_projection(Precision::Bf16),
                )
                .unwrap()
            };
            assert_eq!(
                price(&dense) - price(&base_dense),
                ref_time_bytes * 2,
                "{id}"
            );
        }
    }

    /// The tiny fixtures through the real file pricer: every vector the loader holds is charged
    /// at f32 and every matrix at the compute width, from the file's own headers.
    #[test]
    fn file_pricer_matches_the_loader_widths_on_the_tiny_packages() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        for dir in ["tiny-snapshot", "tiny-base-snapshot"] {
            let weights = fixtures.join(dir).join("model.safetensors");
            let headers = safetensors_path_tensor_headers(&weights).unwrap();
            let elements = |matrices: bool| -> u64 {
                headers
                    .iter()
                    .filter(|h| (h.shape.len() >= 2) == matrices)
                    .map(|h| h.element_count().unwrap())
                    .sum()
            };
            let cfg = gen_core_flux3::resolve_checkpoint(&fixtures.join(dir))
                .unwrap()
                .dit;
            let vectors = headers.iter().filter(|h| h.shape.len() < 2).count();
            assert_eq!(vectors, 2 * (3 * cfg.depth + cfg.depth_single), "{dir}");
            for (precision, width) in [(Precision::Bf16, 2u64), (Precision::Fp32, 4)] {
                assert_eq!(
                    dit_bytes(&weights, precision).unwrap(),
                    elements(true) * width + elements(false) * 4,
                    "{dir} {precision:?}"
                );
                assert_eq!(
                    native_dit_bytes(
                        &weights,
                        precision,
                        NativeDitStorage::Publisher(DitFormat::Dense),
                        &cfg
                    )
                    .unwrap()
                    .0,
                    dit_bytes(&weights, precision).unwrap()
                );
            }
        }
    }

    fn support(contract: &MemoryProviderContract, strategy: MemoryStrategy) -> &'static str {
        match &contract.capability(strategy).unwrap().support {
            MemoryStrategySupport::Implemented => "implemented",
            MemoryStrategySupport::StructurallyNotApplicable { .. } => "not-applicable",
            MemoryStrategySupport::Missing => "missing",
        }
    }

    /// The ladder the route publishes, on every surface it witnesses.
    ///
    /// *Mutations that red this:* declaring `StagedResidency` `Missing`; promoting a bounded
    /// rung to `Implemented` (no lifecycle hook backs it); dropping the eager filter in
    /// `memory_contract_surface_specs`.
    /// Hosted-only twin of the Candle test: the registered pre-fit reference pricer is zero
    /// without references and priced and monotone with them, on both routes.
    #[test]
    fn registered_reference_pricer_is_additive_and_monotone_on_both_routes() {
        let fixtures = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures");
        let registry = crate::provider_registry().unwrap();
        let facts = |canvases: &[(u32, u32)]| gen_core::MemoryReferenceResourceFacts {
            conditioning_tokens: canvases
                .iter()
                .map(|&(w, h)| u64::from(w / 16) * u64::from(h / 16))
                .sum(),
            prepared_canvases: canvases.to_vec(),
        };
        for (id, dir) in [
            (MODEL_ID, "tiny-snapshot"),
            (gen_core::flux3::BASE_MODEL_ID, "tiny-base-snapshot"),
        ] {
            let mut spec = LoadSpec::new(gen_core::WeightsSource::Dir(fixtures.join(dir)));
            // The tiny base package ships only config + DiT; both routes take the distilled
            // package's encoder and autoencoder as components, as the generator tests do.
            spec.components.insert(
                gen_core_flux3::TEXT_ENCODER_COMPONENT.into(),
                gen_core::WeightsSource::Dir(fixtures.join("tiny-snapshot/text_encoder")),
            );
            spec.components.insert(
                gen_core_flux3::AUTOENCODER_COMPONENT.into(),
                gen_core::WeightsSource::File(fixtures.join("tiny-snapshot/ae.safetensors")),
            );
            assert_eq!(
                registry.reference_workspace_bytes(id, &spec, None).unwrap(),
                Some(0)
            );
            let one = registry
                .reference_workspace_bytes(id, &spec, Some(&facts(&[(64, 64)])))
                .unwrap()
                .unwrap();
            let two = registry
                .reference_workspace_bytes(id, &spec, Some(&facts(&[(64, 64), (64, 64)])))
                .unwrap()
                .unwrap();
            assert!(one > 0 && two > one, "{id}: {one} {two}");
        }
    }

    #[test]
    fn the_route_declares_exactly_the_rungs_its_engine_runs() {
        let surfaces = memory_contract_surface_specs();
        assert_eq!(
            surfaces.len(),
            12,
            "dense + MLX affine q4/q8 tiers x 2 offload policies x 2 load shapes"
        );
        let mut selectors: Vec<_> = surfaces.iter().map(|s| s.selector.id()).collect();
        selectors.sort();
        assert_eq!(
            selectors,
            [
                "bf16:resident:deferred",
                "bf16:resident:eager",
                "bf16:sequential:deferred",
                "bf16:sequential:eager",
                "q4:resident:deferred",
                "q4:resident:eager",
                "q4:sequential:deferred",
                "q4:sequential:eager",
                "q8:resident:deferred",
                "q8:resident:eager",
                "q8:sequential:deferred",
                "q8:sequential:eager",
            ]
        );
        for surface in &surfaces {
            let contract = weights_free_memory_strategy_contract(MODEL_ID, &surface.spec).unwrap();
            gen_core_testkit::memory_strategy_conformance(&contract);
            assert_eq!(contract.provider_id, MODEL_ID);
            let calibration = contract.calibration.as_ref().unwrap();
            assert_eq!(
                calibration.fingerprint,
                tier_fingerprint(MEMORY_CALIBRATION_FINGERPRINT, surface.spec.quantize, None)
            );
            gen_core::validate_calibration_fingerprint(&calibration.fingerprint).unwrap();
            assert_eq!(contract.asset_facts, MemoryAssetFacts::default());
            let declared: Vec<&str> = MemoryStrategy::ALL
                .into_iter()
                .map(|strategy| support(&contract, strategy))
                .collect();
            let streamed = surface.spec.load_shape == LoadShape::DeferredMaterialization
                && surface.spec.offload_policy == gen_core::OffloadPolicy::Sequential;
            assert_eq!(
                declared,
                [
                    "implemented",
                    "implemented",
                    "implemented",
                    "implemented",
                    if streamed { "implemented" } else { "missing" },
                ],
                "[{}]",
                surface.selector.id()
            );
            assert!(contract.lifecycle.decode_tiling);
            assert!(contract.lifecycle.attention_chunking);
            assert_eq!(
                contract.lifecycle.transformer_window_materialization,
                streamed
            );
            assert!(contract.lifecycle.synchronized_phase_release);
            assert!(contract.phase_facts.is_some());
        }
    }

    #[test]
    fn optional_upsampler_is_separate_and_charged_once() {
        let mut contract = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        assert!(matches!(
            contract.formula,
            MemoryFormulaKind::PhaseEnvelope { .. }
        ));
        assert!(contract.resident_components().is_empty());
        contract.asset_facts = MemoryAssetFacts {
            base_bytes: 60,
            conditioning_bytes: 10,
            transformer_bytes: 40,
            decoder_bytes: 10,
            overlay_bytes: 0,
        };
        let original = contract.asset_facts;
        let before = contract.total_resident_bytes();
        account_upsampler(
            &mut contract,
            37,
            gen_core::MemoryComponentResidency::WholeRender,
        )
        .unwrap();
        assert_eq!(contract.asset_facts.base_bytes, original.base_bytes);
        assert_eq!(
            contract.asset_facts.conditioning_bytes,
            original.conditioning_bytes
        );
        assert_eq!(contract.asset_facts.overlay_bytes, 37);
        assert_eq!(contract.total_resident_bytes(), before + 37);
        assert_eq!(contract.auxiliary_resident_bytes(), 37);
        assert_eq!(contract.resident_components().len(), 1);
        let component = &contract.resident_components()[0];
        assert_eq!(component.id, "prompt_upsampler");
        assert_eq!(
            component.kind,
            gen_core::MemoryComponentKind::PromptUpsampler
        );
        assert_eq!(component.resident_bytes, 37);
        assert_eq!(
            component.residency,
            gen_core::MemoryComponentResidency::WholeRender
        );
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );
        let mut absent = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        assert!(account_upsampler(
            &mut absent,
            0,
            gen_core::MemoryComponentResidency::WholeRender
        )
        .is_err());
        assert_eq!(absent.asset_facts.overlay_bytes, 0);
    }

    #[test]
    fn upsampler_charge_matches_the_loader_each_policy_actually_runs() {
        let prefix = gen_core::core_llm::defaults::MLX.prefix_cache_bytes;
        assert!(prefix > 0);
        let (resident, whole) = upsampler_charge(37, gen_core::OffloadPolicy::Resident).unwrap();
        assert_eq!(
            resident,
            37 + prefix,
            "a warm default load reserves its prefix-cache budget"
        );
        assert_eq!(whole, gen_core::MemoryComponentResidency::WholeRender);
        let (bounded, evicted) = upsampler_charge(37, gen_core::OffloadPolicy::Sequential).unwrap();
        assert_eq!(bounded, 37, "load_bounded disables the prefix cache");
        let mut staged = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        account_upsampler(&mut staged, bounded, evicted).unwrap();
        let component = &staged.resident_components()[0];
        assert_eq!(component.steady_state_bytes(), 0);
        assert_eq!(component.evicted_bytes(), 37);
        assert!(
            staged.conformance_errors().is_empty(),
            "{:?}",
            staged.conformance_errors()
        );
        assert!(upsampler_charge(u64::MAX, gen_core::OffloadPolicy::Resident).is_err());
    }

    #[test]
    fn fingerprint_is_valid() {
        gen_core::validate_calibration_fingerprint(MEMORY_CALIBRATION_FINGERPRINT).unwrap();
    }

    /// *Mutation that reds this:* dropping either arm of `refuse_unloadable_spec`.
    #[test]
    fn a_spec_no_loader_opens_has_no_contract() {
        let spec = sentinel().with_quant(Quant::Nvfp4);
        match weights_free_memory_strategy_contract(MODEL_ID, &spec) {
            Err(CoreError::Unsupported(_)) => {}
            other => panic!("expected a typed refusal, got {other:?}"),
        }
        assert!(matches!(
            weights_free_memory_strategy_contract("iris_3b", &sentinel()),
            Err(CoreError::Unsupported(_))
        ));
    }

    /// The route gate rejects a reference-carrying, PiD or multi-frame context by name.
    #[test]
    fn route_gate_rejects_foreign_requests() {
        let contract = weights_free_memory_strategy_contract(MODEL_ID, &sentinel()).unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            mlx_gen::request_scope::loaded_tier(&sentinel()),
            MemoryBehaviorRoute {
                mode: MemoryMode::TextToImage,
                reference_count: 0,
                use_pid: false,
                has_phases: true,
                overlay: None,
            },
        )
        .unwrap();
        assert!(matches!(
            safety_check(&sentinel(), &contract, &context),
            MemorySafetyDecision::Accept
        ));
        context.geometry.reference_count = 1;
        match safety_check(&sentinel(), &contract, &context) {
            MemorySafetyDecision::Reject { reason } => {
                assert!(reason.contains("reference"), "{reason}")
            }
            other => panic!("expected a rejection, got {other:?}"),
        }
    }

    #[test]
    fn sw_7014_flux3_execution_registry_and_reference_validation_conform() {
        let registry = crate::provider_registry().unwrap();
        let spec = sentinel().with_offload_policy(gen_core::OffloadPolicy::Sequential);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);

        // Exercise `prepare_execution` + `validate_reference_execution` with ordered references.
        let mut contract = weights_free_memory_strategy_contract(MODEL_ID, &spec).unwrap();
        let ref_img = gen_core::Image {
            width: 128,
            height: 64,
            pixels: vec![1; 128 * 64 * 3],
        };
        let mut req = gen_core::GenerationRequest {
            width: 0,
            height: 0,
            conditioning: vec![gen_core::Conditioning::Reference {
                image: ref_img,
                strength: None,
            }],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(gen_core::Flux3Extension {
                    reference_output: Some(gen_core::flux3::references::ReferenceOutputSize {
                        width: Some(128),
                        height: Some(64),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let ref_plan = gen_core_flux3::references::request_plan(&req)
            .unwrap()
            .expect("reference plan");
        let facts = ref_plan.memory_resources().unwrap();
        let mut ctx = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::StagedResidency,
            mlx_gen::request_scope::loaded_tier(&spec),
            MemoryBehaviorRoute {
                mode: MemoryMode::ImageToImage,
                reference_count: 1,
                use_pid: false,
                has_phases: true,
                overlay: None,
            },
        )
        .unwrap();
        ctx.geometry.width = 128;
        ctx.geometry.height = 64;
        ctx.reference_resources = Some(facts.clone());
        let _ = &mut contract;

        gen_core_flux3::references::validate_reference_execution(
            ctx.geometry,
            Some(&facts),
            &mut req,
        )
        .unwrap();
        assert_eq!((req.width, req.height), (128, 64));

        let mut handle = registered_prepare_execution(&spec, &contract, &ctx)
            .unwrap()
            .expect("flux3 execution handle");
        handle.apply_to_request(&mut req).unwrap();
        assert!(req.memory.unwrap().stage_residency);
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        // Direct unnormalized reference request (default 1024x1024, explicit 128x64 reference_output):
        // `apply_to_request` must normalize `(width, height)` BEFORE generic geometry validation.
        let mut unnormalized = gen_core::GenerationRequest {
            width: 1024,
            height: 1024,
            conditioning: vec![gen_core::Conditioning::Reference {
                image: gen_core::Image {
                    width: 128,
                    height: 64,
                    pixels: vec![1; 128 * 64 * 3],
                },
                strength: None,
            }],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(gen_core::Flux3Extension {
                    reference_output: Some(gen_core::flux3::references::ReferenceOutputSize {
                        width: Some(128),
                        height: Some(64),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut norm_handle = registered_prepare_execution(&spec, &contract, &ctx)
            .unwrap()
            .expect("flux3 execution handle");
        norm_handle.apply_to_request(&mut unnormalized).unwrap();
        assert_eq!((unnormalized.width, unnormalized.height), (128, 64));
        assert!(unnormalized.memory.unwrap().stage_residency);
        norm_handle
            .finish(gen_core::MemoryRunOutcome::Complete)
            .unwrap();

        // Mismatched resolved reference_output must still fail closed.
        let mut mismatched = gen_core::GenerationRequest {
            width: 128,
            height: 64,
            conditioning: vec![gen_core::Conditioning::Reference {
                image: gen_core::Image {
                    width: 128,
                    height: 64,
                    pixels: vec![1; 128 * 64 * 3],
                },
                strength: None,
            }],
            extensions: gen_core::FamilyExtensions {
                flux3: Some(gen_core::Flux3Extension {
                    reference_output: Some(gen_core::flux3::references::ReferenceOutputSize {
                        width: Some(256),
                        height: Some(64),
                    }),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let mut bad_handle = registered_prepare_execution(&spec, &contract, &ctx)
            .unwrap()
            .expect("flux3 execution handle");
        assert!(bad_handle.apply_to_request(&mut mismatched).is_err());
        bad_handle
            .finish(gen_core::MemoryRunOutcome::Canceled)
            .unwrap();

        // Route-derived lifetimes must declare three-stage denoiser shedding before decode.
        assert!(component_lifetimes(MODEL_ID)
            .unwrap()
            .shed_dit_before_decode());
        assert!(component_lifetimes(gen_core::flux3::BASE_MODEL_ID)
            .unwrap()
            .shed_dit_before_decode());
    }
}
