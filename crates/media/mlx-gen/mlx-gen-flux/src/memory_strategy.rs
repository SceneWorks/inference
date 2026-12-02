//! FLUX.1 MLX shared memory-provider contract foundation (SC-15514).
//!
//! This slice exposes the existing two-phase `Residency` lifecycle through the shared provider
//! contract. The clean schnell/dev routes use the shared head-once/tail-tiled native VAE decode and
//! thread the shared bounded-attention kernel through every double- and single-stream block. Control
//! and every loaded overlay remain `Missing` until their additional paths have independent coverage.
//!
//! ## Production calibration identity (sc-22726, epic sc-22723 E1/E4)
//!
//! Every clean schnell/dev base load publishes a production calibration identity keyed on the
//! route and the loaded artifact tier (`bf16`/`q4`/`q8`) — see [`production_calibration_fingerprint`]
//! for the table and [`has_base_cell`] for the routes that have one. The identity is independent
//! of `OffloadPolicy` and `LoadShape`: the worker's base text-to-image path loads
//! `Resident + EagerMaterialization`, and an identity that existed only for
//! `Sequential + DeferredMaterialization` left every resident anchor with nothing to bind. The
//! tier in the string is the tier of the artifact on disk, never the request knob alone: the
//! contract builder proves `LoadSpec::quantize` against the admitted packed inventory's marker or,
//! off the streamable route, against every component's marker and packed content
//! (`crate::artifact_inventory::resolved_artifact_tier`), and a dense snapshot the loader would
//! requantize at runtime publishes no identity. The measured `2026-08-03` FLUX.1-dev Q4 string is
//! preserved byte-for-byte for the (dev, q4) cell; the exact composite pin now gates only the
//! real-weight runner ([`verified_runner_artifact`] / [`validate_runner_gate`]), never the
//! published identity, and the measured-geometry clause in `safety_check` keys on that runner's
//! `DeferredMaterialization` shape. Weights-free registry conformance receives an isolated
//! synthetic identity that never equals a production string.
//!
//! ## Envelope vs. structure in the request route gate (sc-20569 twin)
//!
//! The route gate carries two kinds of clause and they must not be confused — the same distinction
//! SC-20569 established for mlx-gen-sensenova. A **structural** clause (loaded mode/overlay/reference
//! match, PiD requested without a loaded overlay, request phases, decode-tile geometry, transformer
//! streaming eligibility) states what THIS loaded route can do at all — no authority changes that —
//! and stays fail-closed unconditionally. The **envelope** clause (the calibrated-geometry block)
//! states what the `2026-08-03` FLUX.1-dev Q4 campaign MEASURED: clean text-to-image at 1024x1024,
//! batch 1, one frame, zero references. That is a statement about which evidence exists, not about
//! what the engine can render — the shipped `flux_dev` manifest advertises 768x768, 1280x720, and
//! 720x1280 alongside 1024x1024, and counts 1/2/4, and this clause fired on ANY optimized-rung
//! selection regardless of authority, so a legacy/estimated admission at any of those off-cell
//! combinations was refused. Only a context that also claims measured evidence
//! (`optimization_authority == Calibrated`) is held to the measured cell; an `Estimated` claim —
//! exactly what `AdmissionPath::Legacy` in the SceneWorks fit gate carries for an out-of-envelope
//! request — must degrade to the caller's legacy/estimated admission instead of refusing.
//!
//! Every clause inside `route_gate` therefore builds a `CoreError::Msg`, not `CoreError::Unsupported`.
//! `standard_memory_strategy_safety_check` stringifies a route-gate error into
//! `MemorySafetyDecision::Reject` immediately (`error.to_string()`), so nothing downstream can read
//! the type, while `begin_request_with_cleanup` types the surviving string as `Unsupported` once at
//! the request boundary. Building `Unsupported` inside the closure too doubled the prefix into
//! `unsupported: unsupported: …` — the same secondary defect SC-20569 fixed in mlx-gen-sensenova.

use mlx_gen::gen_core::{
    adapter_stack_resident_bytes, AdapterResidencyMode, ComponentLifetimes, Error as CoreError,
    MemoryAssetFacts, MemoryBudget, MemoryCalibrationIdentity, MemoryComponentKind,
    MemoryFormulaVariable, MemoryLowResStartContext, MemoryMode, MemoryOptimizationAuthority,
    MemoryPhase, MemoryPrerequisiteScope, MemoryProviderContract, MemoryRequestScope,
    MemoryResidentComponent, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, ResidentRequestMemory, Result as CoreResult, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RoutePhaseFactsSpec, RoutePrerequisiteEdge,
    RoutePrerequisiteEmission, RouteRecord, RouteStagedResidencyMode, RouteStaticArchitectureFacts,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    StagedWeightSchedule, TransformerComponent,
};
#[cfg(test)]
use mlx_gen::gen_core::{MemoryFormulaKind, MemoryStrategySupport};
use mlx_gen::tiling::TilingConfig;
use mlx_gen::{GenerationRequest, LoadSpec, OffloadPolicy};

pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "flux-one-static-registry-behavior-v2";
pub const MEMORY_CALIBRATION_FINGERPRINT: &str = "flux1-dev-q4-mlx-shared-ladder-2026-08-03-v1";
pub const CALIBRATED_Q4_COMPOSITE_SHA256: &str =
    "9dbbfeec18eb1fb137d264fe74777fe01f2f15cb0a1402f1e47c76c795463fbe";
pub const ATTENTION_CHUNK_SIZE: u32 = mlx_gen::attention::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
/// Native FLUX.1/Z-Image VAE tile geometry in output pixels. These are the production candidates
/// supported by the shared head-once/tail-tiled decoder; PiD owns a separate, disjoint domain.
pub const DECODE_TILE_EDGE: u32 = 512;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512];
pub const DECODE_OVERLAP: u32 = 64;
pub const TRANSFORMER_WINDOW_SIZE: u32 = 1;

fn decode_routes(provider_id: &str) -> CoreResult<mlx_gen_pid::DecodeRoutes> {
    mlx_gen_pid::DecodeRoutes::new_core(
        provider_id,
        DECODE_TILE_EDGES.iter().copied(),
        DECODE_OVERLAP,
    )
}

fn is_known_provider(provider_id: &str) -> bool {
    matches!(
        provider_id,
        crate::FLUX1_SCHNELL_ID | crate::FLUX1_DEV_ID | crate::FLUX1_DEV_CONTROL_ID
    )
}

/// Pixels per latent unit on each spatial axis of the autoencoder `loader::load_vae` builds: one
/// halving per upsampling decoder block of `VaeDecoderConfig::default_z_image()` — the very config
/// handed to `Vae::from_weights` — so three of the four up-blocks give the x8 (SC-22667: this was
/// a bare `8` beside the loader rather than read off it). Shared with `mlx-gen-chroma`, which
/// decodes through the same loader.
pub fn vae_spatial_scale() -> Option<u32> {
    mlx_gen::architecture_facts::vae_spatial_scale_from_downsamples(
        mlx_gen_z_image::vae::VaeDecoderConfig::default_z_image()
            .up_blocks
            .iter()
            .filter(|(_, upsamples)| *upsamples)
            .count(),
    )
}

/// The DiT depth the shared request scope bounds a rung-4 window against: the joint plus single
/// stacks (19 + 38), read off the loader's config rather than restated as a literal (sc-27325).
fn transformer_blocks() -> usize {
    let dit =
        crate::transformer::FluxTransformerConfig::for_variant(crate::config::FluxVariant::Dev);
    dit.num_layers.saturating_add(dit.num_single_layers)
}

/// Architecture axes shared by all three registered FLUX.1 routes (epic SC-22657, E2).
///
/// The DiT axes are this crate's own transformer constants — `transformer::HEADS`,
/// `transformer::HEAD_DIM` and `FluxTransformerConfig`, which the loader builds every variant from.
/// Schnell, Dev and Dev-Control share one DiT and differ only in guidance support and the control
/// overlay, so they publish one set of axes.
///
/// The latent axes are the loader's constants rather than restated literals: [`crate::LATENT_CHANNELS`]
/// and [`crate::LATENT_PATCH_SIZE`] are the reshape `pipeline::pack_latents` / `unpack_latents`
/// execute, and [`vae_spatial_scale`] is read off the decoder config `load_vae` builds.
///
/// `transformer_blocks` is the **sum** of the joint and single stacks (19 + 38): both are
/// transformer blocks the denoiser traverses on every step, and publishing only the joint half would
/// understate the trunk by two thirds.
///
/// `vae_temporal_scale` stays `None` — FLUX.1 is an image model whose autoencoder has no temporal
/// axis, and a structurally absent axis is declared absent, never zero.
fn architecture_facts() -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let dit =
        crate::transformer::FluxTransformerConfig::for_variant(crate::config::FluxVariant::Dev);
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(crate::transformer::HEADS),
        head_dim: mlx_gen::architecture_facts::axis(crate::transformer::HEAD_DIM),
        transformer_blocks: mlx_gen::architecture_facts::axis(
            dit.num_layers.saturating_add(dit.num_single_layers),
        ),
        patch_size: mlx_gen::architecture_facts::axis(crate::LATENT_PATCH_SIZE),
        latent_channels: mlx_gen::architecture_facts::axis(crate::LATENT_CHANNELS),
        vae_spatial_scale: vae_spatial_scale(),
        vae_temporal_scale: None,
        // The DiT's main residual stream is f32; only the modulation path is bf16
        // (`transformer.rs`), so f32 is the activation width the peak is built on.
        activation_dtype_width: Some(mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH),
    }
}

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    let facts = architecture_facts();
    RouteStaticArchitectureFacts {
        attention_heads: facts.attention_heads,
        head_dim: facts.head_dim,
        transformer_blocks: facts.transformer_blocks,
        patch_size: facts.patch_size,
        latent_channels: facts.latent_channels,
        vae_spatial_scale: facts.vae_spatial_scale,
        vae_temporal_scale: facts.vae_temporal_scale,
        activation_dtype_width: facts.activation_dtype_width,
    }
}

const FLUX_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const FLUX_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
const FLUX_WINDOW_SIZES: &[u32] = &[TRANSFORMER_WINDOW_SIZE];
const FLUX_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const FLUX_PREREQUISITES: &[RoutePrerequisiteEdge] = &[RoutePrerequisiteEdge {
    strategy: MemoryStrategy::BoundedTransformerResidency,
    prerequisite: MemoryStrategy::StagedResidency,
    scope: MemoryPrerequisiteScope::EngagedInSameRequest,
    emission: RoutePrerequisiteEmission::Always,
}];
const FLUX_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::TransformerWindowSize,
];

pub(crate) fn flux_memory_contract_spec(route_label: &'static str) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::WhenStagedImplemented,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: FLUX_OVERLAPS,
            clean_base_only: true,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: FLUX_CHUNK_SIZES,
            clean_base_only: true,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: FLUX_WINDOW_SIZES,
            components: FLUX_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::DisallowAllOverlays,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: FLUX_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FLUX_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "flux-one-static-registry-behavior-v2-{route}",
                route_label,
                pins: &[],
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
        phase_facts: Some(RoutePhaseFactsSpec {
            staged_weights: StagedWeightSchedule::TwoStage,
            architecture: None,
            decoder_workspace: None,
        }),
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
            required_precision: Some(mlx_gen::Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::FromWeightPlan,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::DirOnlyWhenCleanBase,
            allow_pid_when_clean_base: true,
            allow_identity: false,
            allow_external_text_encoder: false,
            allow_named_components: false,
        },
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

fn route_for_provider(provider_id: &str) -> CoreResult<RouteRecord> {
    match provider_id {
        crate::FLUX1_SCHNELL_ID => Ok(crate::model::route_schnell()),
        crate::FLUX1_DEV_ID => Ok(crate::model::route_dev()),
        crate::FLUX1_DEV_CONTROL_ID => Ok(crate::model_control::route_dev_control()),
        _ => Err(CoreError::Unsupported(format!(
            "unknown FLUX.1 provider {provider_id}"
        ))),
    }
}

pub(crate) fn validate_load_contract(provider_id: &str, spec: &LoadSpec) -> CoreResult<()> {
    route_for_provider(provider_id)?
        .validate_memory_load(spec, RouteMemoryDerivationMode::Production)
}

fn route_overlay(provider_id: &str, spec: &LoadSpec) -> Option<String> {
    let mut axes = Vec::new();
    if provider_id == crate::FLUX1_DEV_CONTROL_ID || spec.control.is_some() {
        axes.push("control");
    }
    if !spec.extra_controls.is_empty() {
        axes.push("extra-controls");
    }
    if !spec.adapters.is_empty() {
        axes.push("adapters");
    }
    if spec.ip_adapter.is_some() {
        axes.push("ip-adapter");
    }
    if spec.pid.is_some() {
        axes.push("pid");
    }
    if spec.identity.is_some() {
        axes.push("identity");
    }
    if spec.text_encoder.is_some() {
        axes.push("external-text-encoder");
    }
    (!axes.is_empty()).then(|| axes.join("-"))
}

fn route_mode_and_references(provider_id: &str, spec: &LoadSpec) -> (MemoryMode, u32) {
    if provider_id == crate::FLUX1_DEV_CONTROL_ID
        || spec.control.is_some()
        || spec.ip_adapter.is_some()
        || spec.identity.is_some()
    {
        (MemoryMode::ImageToImage, 1)
    } else {
        (MemoryMode::TextToImage, 0)
    }
}

/// Provider-local identities of the auxiliary networks a FLUX.1 load can keep resident.
const IP_ADAPTER_COMPONENT_ID: &str = "flux1.ip_adapter.image_encoder_and_modules";
const PID_COMPONENT_ID: &str = "flux1.pid.student_and_caption_encoder";
const ADAPTER_COMPONENT_ID: &str = "flux1.adapters.forward_residuals";
const CONTROL_COMPONENT_ID: &str = "flux1.control.branch";

/// The **auxiliary networks this load keeps resident alongside the base three**, priced load-exact
/// (epic SC-22657, E1).
///
/// Before this, `build_contract` derived `asset_facts` solely from `component_footprint`, which sums
/// the `text_encoder*` / `transformer` / `vae` subdirs of `spec.weights`. Every auxiliary source
/// lives outside that root, so a load carrying one published the bare-base decomposition with
/// `overlay_bytes == 0` — while declaring [`MemoryFormulaVariable::OverlayBytes`] as an input.
///
/// Which axes are actually materialized, per the loader rather than per `route_overlay`:
///
/// * **IP-adapter** — `load_flux1` builds it unconditionally from a `Dir` spec, on the base schnell
///   and dev routes, and the module doc states it "stays warm-resident either way", i.e. under both
///   offload policies. Two files: `ip_adapter.safetensors` and `image_encoder/model.safetensors`
///   (`loader::load_flux_ip_adapter`), neither cast, so `Stored` is exact.
/// * **Adapters** — `apply_flux_adapters` installs forward-time residuals over the (possibly
///   packed) transformer and explicitly never fuses them, i.e. [`AdapterResidencyMode::Additive`].
/// * **PiD** — `Resident` passes `load_pid = true`, so the student and its Gemma caption encoder are
///   built at load and held; `Sequential` defers to `req.use_pid`, which is a request-scoped
///   decision this load-time contract must not charge unconditionally. Priced on the `Resident`
///   policy only, exactly as mlx-gen-chroma does. `PidEngine::load` prefers Gemma's merged single
///   file and falls back to the shard dir, and neither source is cast.
/// * **Control** — read only by the `flux1_dev_control` route's own loader
///   (`model_control::load_control_transformer_dev`), whose registered footprint is the base
///   `component_footprint`, so the branch is unpriced there too.
///
/// `extra_controls`, `identity` and `text_encoder` are deliberately absent: `validate_load_contract`
/// rejects the load outright for all three and no loader reads them, so there is nothing resident to
/// price.
///
/// Every one of these is `Weights::from_file`d with **no cast**, so stored bytes are materialized
/// bytes and `mlx_gen::safetensors_path_bytes` is exact — no `ResidentProjection::Float32`
/// correction of the kind the SDXL VAE needs (sc-15839). It is used rather than
/// `projected_safetensors_bytes` for a second reason: this runs inside the production contract
/// builder, which several routes call **before** their deferred loader ever opens a file, so an
/// absent overlay source must price zero rather than turn a deferred load into a contract-time
/// refusal. The adapter stack keeps the shared fail-closed helper, because there `None` means an
/// additive stack was requested and could not be sized at all.
///
/// SC-22667 review: the control branch is the one exception to "no cast". It is packed in place by
/// `FluxControlTransformer::quantize` under `spec.quantize`, so it is projected through the shared
/// primitive at the requested tier — and falls back to the same `safetensors_path_bytes` reading on
/// any header error, which keeps the zero-on-absent contract stated above.
fn resident_overlay_components(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<Vec<MemoryResidentComponent>> {
    let mut components = Vec::new();

    if let Some(mlx_gen::WeightsSource::Dir(dir)) = &spec.ip_adapter {
        let adapter = mlx_gen::safetensors_path_bytes(dir.join("ip_adapter.safetensors"));
        let encoder = mlx_gen::safetensors_path_bytes(dir.join("image_encoder/model.safetensors"));
        mlx_gen::request_scope::push_unbounded_overlay(
            &mut components,
            IP_ADAPTER_COMPONENT_ID,
            MemoryComponentKind::IpAdapter,
            adapter.saturating_add(encoder),
        );
    }

    if provider_id == crate::FLUX1_DEV_CONTROL_ID {
        if let Some(mlx_gen::WeightsSource::Dir(source) | mlx_gen::WeightsSource::File(source)) =
            &spec.control
        {
            // SC-22667 review: the control branch follows the requested tier.
            // `load_control_heavy` runs `transformer.quantize(bits)` under `spec.quantize`, and
            // `FluxControlTransformer::quantize` packs the BRANCH alongside the base DiT, so
            // pricing it at its stored width was tier-blind — a Q4 branch is roughly a quarter of
            // that, enough to refuse a fit that would have succeeded. The eligibility test is
            // `quantize_map`'s verbatim: this crate's `pack_all` predicate is `true`, leaving the
            // rank-two `.weight` shape guard as the whole scope. Everything else keeps its stored
            // width, exactly as before, and an already-packed triple is left alone by the shared
            // primitive.
            //
            // `unwrap_or(0)` preserves the zero-on-absent contract the module doc above states:
            // this runs inside the production contract builder, ahead of any deferred load.
            let group_size = mlx_gen::quant::DEFAULT_GROUP_SIZE as usize;
            let bits = spec.quantize.map(mlx_gen::Quant::bits);
            let projection =
                move |tensor: &mlx_gen::gen_core::weightsmeta::SafetensorsTensorHeader| match bits {
                    Some(bits)
                        if tensor.name.ends_with(".weight")
                            && matches!(
                                tensor.shape.as_slice(),
                                [_, input] if *input >= group_size && *input % group_size == 0
                            ) =>
                    {
                        mlx_gen::asset_facts::ResidentProjection::GroupQuantized {
                            bits,
                            group_size,
                        }
                    }
                    _ => mlx_gen::asset_facts::ResidentProjection::Stored,
                };
            mlx_gen::request_scope::push_unbounded_overlay(
                &mut components,
                CONTROL_COMPONENT_ID,
                MemoryComponentKind::ControlBranch,
                mlx_gen::asset_facts::projected_safetensors_bytes(source, projection)
                    .unwrap_or_else(|_| mlx_gen::safetensors_path_bytes(source)),
            );
        }
    }

    if spec.offload_policy == OffloadPolicy::Resident {
        if let Some(pid) = &spec.pid {
            let (mlx_gen::WeightsSource::Dir(checkpoint)
            | mlx_gen::WeightsSource::File(checkpoint)) = &pid.checkpoint;
            let (mlx_gen::WeightsSource::Dir(gemma) | mlx_gen::WeightsSource::File(gemma)) =
                &pid.gemma;
            let merged = gemma.join(mlx_gen_pid::engine::GEMMA_MERGED_FILE);
            let gemma_source = if merged.is_file() {
                merged
            } else {
                gemma.clone()
            };
            let student = mlx_gen::safetensors_path_bytes(checkpoint);
            let caption = mlx_gen::safetensors_path_bytes(&gemma_source);
            mlx_gen::request_scope::push_unbounded_overlay(
                &mut components,
                PID_COMPONENT_ID,
                // `AdapterStack` is the closest existing kind for an auxiliary network installed
                // beside the base model's transformers; what the contract arithmetic consumes is
                // `MemoryComponentKind::is_auxiliary()`, which is true for it.
                MemoryComponentKind::AdapterStack,
                student.saturating_add(caption),
            );
        }
    }

    let adapter_bytes =
        adapter_stack_resident_bytes(&spec.adapters, AdapterResidencyMode::Additive).ok_or_else(
            || {
                CoreError::Unsupported(
                    "flux1: an adapter stack was requested but at least one source could not be \
                     sized; refusing to declare a zero the shared validator would wave through"
                        .to_owned(),
                )
            },
        )?;
    mlx_gen::request_scope::push_unbounded_overlay(
        &mut components,
        ADAPTER_COMPONENT_ID,
        MemoryComponentKind::AdapterStack,
        adapter_bytes,
    );

    Ok(components)
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    let inventory = crate::artifact_inventory::verified_stream_inventory(provider_id, spec);
    runtime_facts_with_inventory(provider_id, spec, inventory.as_ref())
}

fn runtime_facts_with_inventory(
    provider_id: &str,
    spec: &LoadSpec,
    inventory: Option<&crate::artifact_inventory::PackedArtifactInventory>,
) -> CoreResult<RouteMemoryRuntimeFacts> {
    if !is_known_provider(provider_id) {
        return Err(CoreError::Unsupported(format!(
            "unknown FLUX.1 provider {provider_id}"
        )));
    }
    if let Some(inventory) = inventory {
        inventory.ensure_unchanged()?;
        if inventory.composite_sha256().len() != 64
            || !inventory
                .transformer_source()
                .canonical_path()
                .is_absolute()
        {
            return Err(CoreError::Unsupported(
                "flux1: verified packed inventory has an invalid composite or transformer pin"
                    .to_owned(),
            ));
        }
    }
    let footprint = crate::model::component_footprint(spec)?;
    let overlays = resident_overlay_components(provider_id, spec)?;
    // SC-22667 (E1): the contract declares `OverlayBytes` as a formula variable beside the typed
    // auxiliary component list so overlay bytes are never duplicated or dropped.
    let overlay_bytes = overlays
        .iter()
        .try_fold(0_u64, |total, component| {
            total.checked_add(component.resident_bytes)
        })
        .ok_or_else(|| CoreError::Msg("flux1: overlay byte sum overflow".to_owned()))?;
    let calibration = production_calibration_identity(provider_id, spec, inventory);
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: footprint
                .text_encoder
                .saturating_add(footprint.dit)
                .saturating_add(footprint.vae),
            conditioning_bytes: footprint.text_encoder,
            transformer_bytes: footprint.dit,
            decoder_bytes: footprint.vae,
            overlay_bytes,
        },
        resident_components: overlays,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: Some(calibration),
        streamable_override: Some(inventory.is_some()),
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

/// Production contract. Filesystem-backed asset facts are real; rung 4 is declared loadable only
/// for an exact pinned packed inventory, and every clean base route carries its per-tier
/// production calibration identity regardless of offload policy or load shape.
pub fn memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    route_for_provider(provider_id)?.memory_contract_for_route(spec)
}

/// Production admission with an inventory already resolved by the loader. Keeping validation in
/// this wrapper prevents loaded generators from bypassing the exact source/component contract while
/// still letting the base loader reuse its single inventory snapshot.
pub(crate) fn validated_memory_strategy_contract_with_inventory(
    provider_id: &str,
    spec: &LoadSpec,
    inventory: Option<&crate::artifact_inventory::PackedArtifactInventory>,
) -> CoreResult<MemoryProviderContract> {
    validate_load_contract(provider_id, spec)?;
    memory_strategy_contract_with_inventory(provider_id, spec, inventory)
}

/// Verify and identify the exact deferred packed artifact used by a real-weight evidence runner.
///
/// This is deliberately evidence-only: it performs the same full pinned inventory/content admission
/// as production rung 4 and returns that inventory's composite SHA-256, but it does not grant or
/// mutate a production calibration identity.
#[doc(hidden)]
pub fn verified_runner_artifact(provider_id: &str, spec: &LoadSpec) -> CoreResult<String> {
    if !crate::artifact_inventory::structurally_streamable(provider_id, spec) {
        return Err(CoreError::Unsupported(format!(
            "{provider_id}: runner artifact verification requires Sequential + DeferredMaterialization on a clean bf16/Q4/Q8 base route"
        )));
    }
    let inventory = crate::artifact_inventory::verified_stream_inventory(provider_id, spec)
        .ok_or_else(|| {
            CoreError::Unsupported(format!(
                "{provider_id}: runner artifact failed exact pinned inventory/content verification"
            ))
        })?;
    let contract = memory_strategy_contract_with_inventory(provider_id, spec, Some(&inventory))?;
    validate_runner_gate(provider_id, inventory.composite_sha256(), &contract)?;
    inventory.ensure_unchanged()?;
    Ok(inventory.composite_sha256().to_owned())
}

/// The production calibration identity a base load publishes, bound to the artifact it loads.
///
/// The (provider, tier) string comes from [`production_calibration_fingerprint`]; what this
/// function adds is the proof that the requested tier is the tier of the artifact on disk
/// (sc-22726 review): with an admitted packed inventory the tier is its pinned marker
/// (`PackedArtifactInventory::resolved_quant`); without one — the worker's
/// `Resident + EagerMaterialization` shape, or any non-streamable snapshot — it is resolved
/// header-only from every component's marker and packed content
/// (`crate::artifact_inventory::resolved_artifact_tier`). A snapshot whose resolved tier is not
/// `spec.quantize` publishes `None`: a dense snapshot loaded with `quantize = Some(_)` is a
/// runtime requantization (`warn_sequential_requantize`) whose peak no anchor measured, and a
/// packed snapshot loaded with `quantize = None` is not a shipped load shape either.
fn production_calibration_identity(
    provider_id: &str,
    spec: &LoadSpec,
    inventory: Option<&crate::artifact_inventory::PackedArtifactInventory>,
) -> Option<MemoryCalibrationIdentity> {
    if !has_base_cell(provider_id, spec) {
        return None;
    }
    let artifact_tier = match inventory {
        Some(inventory) => inventory.resolved_quant(),
        None => crate::artifact_inventory::resolved_artifact_tier(spec).ok()?,
    };
    if artifact_tier != spec.quantize {
        return None;
    }
    production_calibration_fingerprint(provider_id, spec)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

/// Artifact-tier label of a FLUX.1 base load, as the loader resolves it: a prepacked Q4/Q8
/// turnkey carries its matching `LoadSpec::quantize` (a checked no-op against the component
/// marker) and a dense snapshot carries `None`. `None` for a non-bf16 execution precision or a
/// tier this family does not ship. Shared with `mlx-gen-pulid`, which rides the same backbone.
pub fn calibration_tier_label(spec: &LoadSpec) -> Option<&'static str> {
    if spec.precision != mlx_gen::Precision::Bf16 {
        return None;
    }
    match spec.quantize {
        None => Some("bf16"),
        Some(mlx_gen::Quant::Q4) => Some("q4"),
        Some(mlx_gen::Quant::Q8) => Some("q8"),
        Some(_) => None,
    }
}

/// Whether `spec` on `provider_id` is a load that has a measurable base cell at all: a clean
/// schnell/dev route (no overlay — adapters, IP-adapter, PiD, identity, external text encoder,
/// control), bf16 execution, and a shipped `bf16`/`q4`/`q8` tier. Non-allocating; the
/// (provider, tier) string itself is [`production_calibration_fingerprint`], and the binding of
/// that string to the artifact on disk is the contract builder's job. Shared with
/// `mlx-gen-pulid`, which rides the same backbone.
pub fn has_base_cell(provider_id: &str, spec: &LoadSpec) -> bool {
    matches!(provider_id, crate::FLUX1_SCHNELL_ID | crate::FLUX1_DEV_ID)
        && route_overlay(provider_id, spec).is_none()
        && calibration_tier_label(spec).is_some()
}

/// Production calibration identity table of the clean FLUX.1 base routes, keyed on
/// (provider, tier).
///
/// `None` exactly when [`has_base_cell`] is false. The measured FLUX.1-dev Q4 key
/// [`MEMORY_CALIBRATION_FINGERPRINT`] is returned unchanged for (dev, q4); every other cell is
/// `flux1-<route>-<tier>-mlx-shared-ladder-v1`. Offload policy and load shape are deliberately
/// not inputs (sc-22726): the identity names the artifact the evidence was captured against, and
/// `MemoryCalibrationIdentity::load_shape` carries the materialization axis separately.
///
/// This is the table, not the binding: the tier here is `spec.quantize`, and only the production
/// contract builder — which proves that tier against the artifact's markers and content before
/// publishing — may turn one of these strings into a contract identity.
pub fn production_calibration_fingerprint(provider_id: &str, spec: &LoadSpec) -> Option<String> {
    if !has_base_cell(provider_id, spec) {
        return None;
    }
    let table = MEMORY_PROFILE.fingerprint?;
    let route = table.route(provider_id)?;
    let tier = calibration_tier_label(spec)?;
    Some(table.render(route, tier))
}

/// The FLUX.1 MLX memory profile (sc-27307). Only the fingerprint spelling is profile data: the
/// safety gate, fixtures and begin path read the loaded `LoadSpec` (the route mode, references and
/// overlay it implies, and its PiD overlay), which a profile gate deliberately cannot see, so they
/// stay provider-owned.
const MEMORY_PROFILE: mlx_gen::gen_core::ProviderMemoryProfile =
    mlx_gen::gen_core::ProviderMemoryProfile {
        fingerprint: Some(mlx_gen::gen_core::MemoryFingerprintTable {
            template: "flux1-{route}-{tier}-mlx-shared-ladder-v1",
            routes: &[
                (crate::FLUX1_SCHNELL_ID, "schnell"),
                (crate::FLUX1_DEV_ID, "dev"),
            ],
            pins: &[mlx_gen::gen_core::MemoryFingerprintPin {
                route: "dev",
                tier: "q4",
                fingerprint: MEMORY_CALIBRATION_FINGERPRINT,
            }],
        }),
        ..mlx_gen::gen_core::ProviderMemoryProfile::STANDARD
    };

/// Fail closed unless the real-weight runner is bound to the exact measured production key.
pub fn validate_runner_gate(
    provider_id: &str,
    artifact_sha256: &str,
    contract: &MemoryProviderContract,
) -> CoreResult<()> {
    let valid = provider_id == crate::FLUX1_DEV_ID
        && artifact_sha256 == CALIBRATED_Q4_COMPOSITE_SHA256
        && contract.provider_id == provider_id
        && contract.calibration.as_ref().is_some_and(|identity| {
            identity.fingerprint == MEMORY_CALIBRATION_FINGERPRINT
                && identity.load_shape == mlx_gen::LoadShape::DeferredMaterialization
                && identity.load_shape == contract.load_shape
        });
    if !valid {
        return Err(CoreError::Unsupported(format!(
            "{provider_id}: runner artifact/contract does not match the calibrated FLUX.1-dev Q4 key"
        )));
    }
    Ok(())
}

pub(crate) fn memory_strategy_contract_with_inventory(
    provider_id: &str,
    spec: &LoadSpec,
    inventory: Option<&crate::artifact_inventory::PackedArtifactInventory>,
) -> CoreResult<MemoryProviderContract> {
    let route = route_for_provider(provider_id)?;
    let runtime = runtime_facts_with_inventory(provider_id, spec, inventory)?;
    route.derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        runtime,
    )
}

/// Declaration-equivalent, zero-filesystem contract used only by registry conformance.
#[doc(hidden)]
pub fn weights_free_memory_strategy_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> CoreResult<MemoryProviderContract> {
    route_for_provider(provider_id)?.weights_free_memory_contract(spec)
}

#[cfg(test)]
fn surface_selector_matches_spec(
    surface: &mlx_gen::gen_core::MemoryContractSurfaceSpec,
) -> CoreResult<()> {
    use mlx_gen::gen_core::MemoryContractSurfaceTier;

    let tier_matches = match surface.resolved_artifact_tier() {
        MemoryContractSurfaceTier::Bf16 => {
            surface.spec.precision == mlx_gen::Precision::Bf16 && surface.spec.quantize.is_none()
        }
        MemoryContractSurfaceTier::Q4 => surface.spec.quantize == Some(mlx_gen::Quant::Q4),
        MemoryContractSurfaceTier::Q8 => surface.spec.quantize == Some(mlx_gen::Quant::Q8),
        MemoryContractSurfaceTier::Nvfp4 | MemoryContractSurfaceTier::Fp8Rowwise => false,
    };
    let plain = surface.spec.adapters.is_empty()
        && surface.spec.control.is_none()
        && surface.spec.extra_controls.is_empty()
        && surface.spec.ip_adapter.is_none()
        && surface.spec.pid.is_none()
        && surface.spec.identity.is_none()
        && surface.spec.text_encoder.is_none()
        && surface.spec.components.is_empty();
    if tier_matches
        && plain
        && matches!(surface.spec.weights, mlx_gen::WeightsSource::Dir(_))
        && surface.selector.offload_policy == surface.spec.offload_policy
        && surface.selector.load_shape == surface.spec.load_shape
    {
        Ok(())
    } else {
        Err(CoreError::Unsupported(format!(
            "FLUX.1 memory surface selector '{}' does not match its plain registry LoadSpec",
            surface.selector.id()
        )))
    }
}

/// Resolve the finite registry surface from the selector's explicit artifact tier.
#[cfg(test)]
pub(crate) fn weights_free_memory_surface_contract(
    provider_id: &str,
    surface: &mlx_gen::gen_core::MemoryContractSurfaceSpec,
) -> CoreResult<MemoryProviderContract> {
    surface_selector_matches_spec(surface)?;
    route_for_provider(provider_id)?.derive_memory_contract(
        &surface.spec,
        RouteMemoryDerivationMode::WeightsFree {
            resolved_tier: Some(surface.selector.tier),
        },
    )
}

pub(crate) fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let route_gate = || {
        let (expected_mode, expected_references) =
            route_mode_and_references(&contract.provider_id, spec);
        if context.mode != expected_mode
            || context.geometry.reference_count != expected_references
            || context.overlay != route_overlay(&contract.provider_id, spec)
        {
            return Err(CoreError::Msg(format!(
                "{}: memory route does not match the loaded mode/overlay",
                contract.provider_id
            )));
        }
        if context.use_pid && spec.pid.is_none() {
            return Err(CoreError::Msg(format!(
                "{}: PiD was requested without a loaded PiD overlay",
                contract.provider_id
            )));
        }
        if context.has_phases {
            return Err(CoreError::Msg(format!(
                "{}: FLUX.1 memory routes are single-phase",
                contract.provider_id
            )));
        }
        // sc-20569 twin: `claims_measured_evidence` is the same envelope/structure discriminator the
        // SenseNova route gate uses. An optimized rung admitted behind a legacy/estimated authority
        // has NOT claimed to be graded against the measured cell, so it must degrade to admission
        // instead of refusing; only a `Calibrated` claim off the measured cell fails closed, because
        // admitting THAT would grade a request against evidence captured at a different geometry.
        let claims_measured_evidence =
            context.optimization_authority == MemoryOptimizationAuthority::Calibrated;
        // sc-22726: the (dev, q4) string is now published for every load shape of every dev Q4
        // artifact, but the 2026-08-03 evidence behind this clause was captured on exactly one of
        // them — the `Sequential + DeferredMaterialization` runner shape `validate_runner_gate`
        // pins. Key the measured-geometry envelope on that shape, not on the string alone: a
        // `Resident + EagerMaterialization` dev-q4 contract carries the same string but binds a
        // resident anchor recorded at whatever geometry the catalog measured, and this clause
        // must not refuse a `Calibrated` request at that geometry.
        if contract.calibration.as_ref().is_some_and(|identity| {
            identity.fingerprint == MEMORY_CALIBRATION_FINGERPRINT
                && identity.load_shape == mlx_gen::LoadShape::DeferredMaterialization
        }) && context.selection.strategy.is_optimized()
            && claims_measured_evidence
            && (context.mode != MemoryMode::TextToImage
                || context.geometry.reference_count != 0
                || context.geometry.width != 1024
                || context.geometry.height != 1024
                || context.geometry.batch != 1
                || context.geometry.frames != 1
                || context.use_pid
                || context.overlay.is_some())
        {
            return Err(CoreError::Msg(format!(
                "{}: calibrated memory geometry is exactly clean text-to-image 1024x1024, batch 1, one frame, and zero references",
                contract.provider_id
            )));
        }
        if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
            let routes = decode_routes(&contract.provider_id)?;
            routes
                .validate(
                    context.use_pid,
                    context.selection.parameters.decode_tile_edge,
                    context.selection.parameters.decode_overlap,
                )
                .map_err(CoreError::Msg)?;
        }
        if contract.engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        ) && !contract.lifecycle.transformer_window_materialization
        {
            return Err(CoreError::Msg(format!(
                "{}: transformer streaming requires the verified Sequential + DeferredMaterialization route",
                contract.provider_id
            )));
        }
        if let Some(low_res_ctx) = context.low_res_start() {
            if let Some(plan) = &low_res_ctx.plan {
                let variant = match contract.provider_id.as_str() {
                    crate::FLUX1_SCHNELL_ID => crate::config::FluxVariant::Schnell,
                    crate::FLUX1_DEV_ID => crate::config::FluxVariant::Dev,
                    _ => {
                        return Err(CoreError::Msg(format!(
                            "{}: low_res_start is only supported on base FLUX.1 routes",
                            contract.provider_id
                        )));
                    }
                };
                if context.geometry.reference_count > 0 || context.overlay.is_some() {
                    return Err(CoreError::Msg(format!(
                        "{}: low_res_start cannot be combined with reference or control conditioning",
                        contract.provider_id
                    )));
                }
                if plan.full_width != context.geometry.width
                    || plan.full_height != context.geometry.height
                {
                    return Err(CoreError::Msg(format!(
                        "{}: low_res_start plan full geometry {}x{} does not match admitted {}x{}",
                        contract.provider_id,
                        plan.full_width,
                        plan.full_height,
                        context.geometry.width,
                        context.geometry.height
                    )));
                }
                evaluate_mlx_flux1_low_res_admission(
                    variant,
                    context.predicted_peak_bytes,
                    low_res_ctx.evidence_basis,
                    context.budget,
                    Some(plan),
                    context.geometry.batch,
                    &low_res_ctx.posture,
                )
                .map_err(|refusal| CoreError::Msg(refusal.to_string()))?;
            }
        }
        Ok(())
    };
    mlx_gen::gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(mlx_gen::request_scope::loaded_tier(spec)),
        Some(&route_gate),
    )
}

/// Qualify the conservative transition bound for an MLX FLUX.1 (`flux1_schnell`, `flux1_dev`)
/// `low_res_start` trajectory (`§6.12`, `E4`, `SW-6941`, `SW-7216`).
pub fn qualify_mlx_flux1_low_res_transition_bound(
    variant: crate::config::FluxVariant,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: mlx_gen::gen_core::EvidencePeakBasis,
    plan: &mlx_gen::gen_core::ResolvedLowResStartPlan,
    batch: u32,
) -> CoreResult<mlx_gen::gen_core::LowResTransitionCoverageTrace> {
    mlx_gen::gen_core::qualify_flux1_low_res_transition_bound(
        ordinary_t2i_peak_bytes,
        evidence_basis,
        plan,
        batch,
        crate::LATENT_CHANNELS as u32,
        8,
        crate::LATENT_PATCH_SIZE as u32,
        variant.max_sequence_length() as u32,
        crate::transformer::HEAD_DIM as u32,
    )
}

/// Evaluate MLX FLUX.1 memory admission for a request with optional `low_res_start` (`§6.12`, `E4`, `SW-6941`, `SW-7216`).
pub fn evaluate_mlx_flux1_low_res_admission(
    variant: crate::config::FluxVariant,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: mlx_gen::gen_core::EvidencePeakBasis,
    budget: mlx_gen::gen_core::MemoryBudget,
    low_res_plan: Option<&mlx_gen::gen_core::ResolvedLowResStartPlan>,
    batch: u32,
    posture: &mlx_gen::gen_core::LowResTransitionPricingPosture,
) -> std::result::Result<
    mlx_gen::gen_core::LowResTransitionAdmissionReceipt,
    mlx_gen::gen_core::LowResTransitionAdmissionRefusal,
> {
    mlx_gen::gen_core::evaluate_low_res_transition_admission(
        variant.id(),
        ordinary_t2i_peak_bytes,
        evidence_basis,
        budget,
        low_res_plan,
        batch,
        crate::LATENT_CHANNELS as u32,
        8,
        posture,
    )
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    safety_check(spec, contract, context)
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> CoreResult<Vec<mlx_gen::gen_core::MemoryBehaviorFixture>> {
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let (mode, reference_count) = route_mode_and_references(&contract.provider_id, spec);
    let context = mlx_gen::gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        mlx_gen::request_scope::loaded_tier(spec),
        mlx_gen::gen_core::MemoryBehaviorRoute {
            mode,
            reference_count,
            use_pid: spec.pid.is_some(),
            has_phases: false,
            overlay: route_overlay(&contract.provider_id, spec),
        },
    )?;
    let mut fixture = mlx_gen::gen_core::MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free FLUX.1 memory behavior".to_owned();
    fixture.request.features.phases = None;
    fixture.request.features.pid = spec
        .pid
        .is_some()
        .then(mlx_gen::gen_core::PidParams::enabled);
    let reference = || mlx_gen::media::Image {
        width: 1,
        height: 1,
        pixels: vec![0, 0, 0],
    };
    fixture.request.conditioning = match contract.provider_id.as_str() {
        crate::FLUX1_DEV_CONTROL_ID => vec![mlx_gen::Conditioning::Control {
            image: reference(),
            kind: mlx_gen::ControlKind::Pose,
            scale: Some(1.0),
        }],
        _ if spec.ip_adapter.is_some() => vec![mlx_gen::Conditioning::Reference {
            image: reference(),
            strength: Some(1.0),
        }],
        _ => Vec::new(),
    };
    Ok(vec![fixture])
}

pub(crate) fn flux_component_lifetimes(provider_id: &str) -> CoreResult<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &route_for_provider(provider_id)?.structure.residency,
    ))
}

#[allow(clippy::too_many_arguments)]
fn flux_low_res_request_validator(
    provider_id: &'static str,
    has_reference_or_overlay: bool,
    low_res_context: Option<MemoryLowResStartContext>,
    predicted_peak_bytes: u64,
    budget: MemoryBudget,
    batch: u32,
) -> impl Fn(&GenerationRequest) -> CoreResult<()> + 'static {
    move |request| {
        let admitted_plan = low_res_context.as_ref().and_then(|ctx| ctx.plan.as_ref());
        let Some(_spec) = &request.features.low_res_start else {
            if admitted_plan.is_some() {
                return Err(CoreError::Unsupported(format!(
                    "{provider_id}: request low_res_start plan changed after memory admission"
                )));
            }
            return Ok(());
        };
        let variant = match provider_id {
            crate::FLUX1_SCHNELL_ID => crate::config::FluxVariant::Schnell,
            crate::FLUX1_DEV_ID => crate::config::FluxVariant::Dev,
            _ => {
                return Err(CoreError::Unsupported(format!(
                    "{provider_id}: low_res_start is only supported on base FLUX.1 routes"
                )));
            }
        };
        if has_reference_or_overlay {
            return Err(CoreError::Unsupported(format!(
                "{provider_id}: low_res_start cannot be combined with reference or control conditioning"
            )));
        }
        let plan = crate::model::compile_trajectory_for(
            variant,
            &crate::model::descriptor_for(variant),
            request,
        )?;
        let resolved_plan = plan.low_res_start().copied().ok_or_else(|| {
            CoreError::Unsupported(format!("{provider_id}: low_res_start plan did not resolve"))
        })?;
        if let Some(expected_plan) = admitted_plan {
            if &resolved_plan != expected_plan {
                return Err(CoreError::Unsupported(format!(
                    "{provider_id}: request low_res_start plan changed after memory admission"
                )));
            }
        }
        let (evidence_basis, posture) = match &low_res_context {
            Some(ctx) => (ctx.evidence_basis, ctx.posture),
            None => (
                mlx_gen::gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
                mlx_gen::gen_core::LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
            ),
        };
        evaluate_mlx_flux1_low_res_admission(
            variant,
            predicted_peak_bytes,
            evidence_basis,
            budget,
            Some(&resolved_plan),
            batch,
            &posture,
        )
        .map_err(|refusal| CoreError::Unsupported(refusal.to_string()))?;
        Ok(())
    }
}

pub(crate) fn registered_prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn prepare_execution(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    prepare_execution_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn prepare_execution_with_cleanup(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<MemoryRunHandle<'static>>> {
    let lifetimes = flux_component_lifetimes(provider_id)?;
    let validator = flux_low_res_request_validator(
        provider_id,
        context.geometry.reference_count > 0 || context.overlay.is_some(),
        context.low_res_start(),
        context.predicted_peak_bytes,
        context.budget,
        context.geometry.batch,
    );
    mlx_gen::request_scope::prepare_mlx_execution_with_cleanup(
        safety_check(spec, contract, context),
        cleanup,
        provider_id,
        contract,
        context,
        move |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(transformer_blocks())?
                .with_request_validator(validator))
        },
    )
}

pub(crate) fn registered_begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<Box<dyn MemoryRequestScope>>> {
    begin_request_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::None,
    )
}

pub(crate) fn begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> CoreResult<Option<Box<dyn MemoryRequestScope + 'static>>> {
    begin_request_with_cleanup(
        provider_id,
        spec,
        contract,
        context,
        mlx_gen::request_scope::MlxScopeCleanup::Device,
    )
}

fn begin_request_with_cleanup(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    cleanup: mlx_gen::request_scope::MlxScopeCleanup,
) -> CoreResult<Option<Box<dyn MemoryRequestScope + 'static>>> {
    let validator = flux_low_res_request_validator(
        provider_id,
        context.geometry.reference_count > 0 || context.overlay.is_some(),
        context.low_res_start(),
        context.predicted_peak_bytes,
        context.budget,
        context.geometry.batch,
    );
    // The one place a refused route becomes a TYPED error. `MemorySafetyDecision::Reject` carries an
    // already-rendered string, so the route gate deliberately hands back plain reasons (see
    // `safety_check`) and the `unsupported: ` prefix is applied exactly once, here.
    mlx_gen::request_scope::begin_scope(safety_check(spec, contract, context), cleanup, move || {
        let routes = decode_routes(provider_id)?;
        let mut config = mlx_gen::request_scope::MlxRequestScopeConfig::new(
            provider_id,
            context.geometry,
            contract.generation_memory(&context.selection),
            context.use_pid,
            transformer_blocks(),
            move |use_pid, edge, overlap| {
                routes
                    .validate(use_pid, Some(edge), Some(overlap))
                    .map_err(CoreError::Unsupported)
            },
        )?;
        config.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
        config.transformer_window =
            mlx_gen::request_scope::selected_transformer_window(contract, context);
        config.set_request_validator(validator);
        Ok(config)
    })
}

/// Rung 3: the shared constrained-budget plan (an unselected request keeps the exact historical
/// unbounded, uncancellable plan).
pub(crate) use mlx_gen::request_scope::constrained_attention_plan as attention_plan;

/// Resolve an explicitly selected native VAE tile plan. Unselected requests return `None`, keeping
/// the historical one-pass decode exactly intact. PiD is deliberately handled before this plan at
/// the decode call site and therefore never inherits native VAE geometry.
pub(crate) fn decode_tiling(req: &GenerationRequest) -> mlx_gen::Result<Option<TilingConfig>> {
    mlx_gen::request_scope::requested_decode_tiling_with_law(
        "flux1",
        &mlx_gen::gen_core::KL2D_16CH_TILING_LAW,
        req.memory,
        DECODE_TILE_EDGES,
        DECODE_TILE_EDGE,
        DECODE_OVERLAP,
        |_, _| {
            if req.cancel.is_cancelled() {
                Err(mlx_gen::Error::Canceled)
            } else {
                Ok(())
            }
        },
    )
}

/// Request-local conformance fault at a completed physical phase boundary. The shared request floor
/// authorizes this pair; production requests leave both fields unset.
pub(crate) fn calibration_fault(
    req: &GenerationRequest,
    phase: MemoryPhase,
    provider_id: &str,
) -> mlx_gen::Result<()> {
    match req.memory {
        Some(memory)
            if memory.calibration_fault_harness_authorized
                && memory.calibration_error_phase == Some(phase) =>
        {
            Err(mlx_gen::Error::Msg(format!(
                "{provider_id}: injected memory-strategy calibration error at {phase:?}"
            )))
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::attention::AttentionBudget;
    use mlx_gen::gen_core::MemoryNumericTier;
    use mlx_gen::WeightsSource;

    fn sequential_spec() -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
    }

    fn sequential_spec_for(provider_id: &str) -> LoadSpec {
        let mut spec = sequential_spec();
        if provider_id == crate::FLUX1_DEV_CONTROL_ID {
            spec.control = Some(WeightsSource::File("/control.safetensors".into()));
        }
        spec
    }

    fn write_exact_snapshot(root: &std::path::Path, quant: Option<mlx_gen::Quant>) {
        crate::artifact_inventory::write_test_snapshot(root, quant);
    }

    /// Feature-end review (SC-22667, E1): `load_flux1` materializes an XLabs IP-adapter, a PiD pair
    /// and an additive adapter stack beside the base three, and `build_contract` used to publish
    /// `overlay_bytes == 0` for all of them — while already declaring `OverlayBytes` as a formula
    /// input. Each is now declared once in `overlay_bytes` and once as a typed component, and
    /// `base_bytes` stays exactly the sum of the three base-model fields.
    ///
    /// Mutation that fails this: passing `Vec::new()` at the production `build_contract` call site
    /// instead of `resident_overlay_components(provider_id, spec)?` — `overlay_bytes` drops to 0,
    /// `resident_components()` empties, and the formula falls back to `PhaseEnvelope`.
    #[test]
    fn loaded_auxiliary_networks_are_declared_as_overlay_components() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        write_exact_snapshot(&root, Some(mlx_gen::Quant::Q4));

        let clean = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(OffloadPolicy::Resident)
            .with_quant(mlx_gen::Quant::Q4);
        let base = memory_strategy_contract(crate::FLUX1_DEV_ID, &clean).unwrap();
        assert_eq!(base.asset_facts.overlay_bytes, 0);
        assert!(base.resident_components().is_empty());
        assert!(
            matches!(base.formula, MemoryFormulaKind::PhaseEnvelope { .. }),
            "a clean base route must stay on the componentless formula"
        );

        // An XLabs IP-adapter directory: `loader::load_flux_ip_adapter` opens exactly these two
        // files and casts neither, so stored bytes are the resident bytes. They live OUTSIDE the
        // three snapshot subdirs `component_footprint` sums, which is why the base decomposition
        // below must not move.
        let ip = root.join("ip");
        std::fs::create_dir_all(ip.join("image_encoder")).unwrap();
        std::fs::write(ip.join("ip_adapter.safetensors"), vec![0_u8; 512]).unwrap();
        std::fs::write(ip.join("image_encoder/model.safetensors"), vec![0_u8; 1024]).unwrap();
        // A PiD pair, which only a `Resident` load holds unconditionally.
        let pid = root.join("pid.safetensors");
        std::fs::write(&pid, vec![0_u8; 256]).unwrap();
        let gemma = root.join("gemma");
        std::fs::create_dir_all(&gemma).unwrap();
        std::fs::write(gemma.join("shard.safetensors"), vec![0_u8; 128]).unwrap();
        // An additive LoRA stack.
        let lora = root.join("lora.safetensors");
        std::fs::write(&lora, vec![0_u8; 64]).unwrap();

        let mut spec = clean
            .clone()
            .with_pid(WeightsSource::File(pid), WeightsSource::Dir(gemma));
        spec.ip_adapter = Some(WeightsSource::Dir(ip));
        spec.adapters.push(mlx_gen::AdapterSpec::new(
            lora,
            1.0,
            mlx_gen::AdapterKind::Lora,
        ));

        let contract = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        assert_eq!(
            contract.asset_facts.overlay_bytes,
            512 + 1024 + 256 + 128 + 64
        );
        assert_eq!(
            contract.auxiliary_resident_bytes(),
            contract.asset_facts.overlay_bytes
        );
        assert_eq!(
            contract.asset_facts.base_bytes, base.asset_facts.base_bytes,
            "an auxiliary network must never move the base decomposition"
        );
        let ids: Vec<&str> = contract
            .resident_components()
            .iter()
            .map(|component| component.id.as_str())
            .collect();
        assert_eq!(
            ids,
            vec![
                IP_ADAPTER_COMPONENT_ID,
                PID_COMPONENT_ID,
                ADAPTER_COMPONENT_ID
            ]
        );
        assert_eq!(
            contract.resident_components()[0].kind,
            MemoryComponentKind::IpAdapter
        );
        assert!(
            contract.conformance_errors().is_empty(),
            "{:?}",
            contract.conformance_errors()
        );

        // The PiD pair is request-selected under `Sequential` (`load_pid` follows `req.use_pid`
        // there), so a load-time contract must not charge it.
        let sequential = spec.clone().with_offload_policy(OffloadPolicy::Sequential);
        let sequential = memory_strategy_contract(crate::FLUX1_DEV_ID, &sequential).unwrap();
        assert_eq!(sequential.asset_facts.overlay_bytes, 512 + 1024 + 64);

        // An additive stack that cannot be sized fails closed rather than declaring a zero.
        let mut unsizable = clean;
        unsizable.adapters.push(mlx_gen::AdapterSpec::new(
            root.join("absent.safetensors"),
            1.0,
            mlx_gen::AdapterKind::Lora,
        ));
        assert!(memory_strategy_contract(crate::FLUX1_DEV_ID, &unsizable).is_err());
    }

    /// AC (SC-22662): every registered FLUX.1 route publishes the axes of the DiT it runs, derived
    /// from this crate's own transformer constants, and passes the shared facts conformance check.
    #[test]
    fn architecture_facts_follow_the_crate_transformer_constants() {
        for provider in [
            crate::FLUX1_SCHNELL_ID,
            crate::FLUX1_DEV_ID,
            crate::FLUX1_DEV_CONTROL_ID,
        ] {
            let spec = sequential_spec_for(provider);
            let contract = weights_free_memory_strategy_contract(provider, &spec).unwrap();
            assert_eq!(
                contract.architecture_facts,
                mlx_gen::gen_core::MemoryArchitectureFacts {
                    attention_heads: Some(24),
                    head_dim: Some(128),
                    // 19 joint + 38 single blocks.
                    transformer_blocks: Some(57),
                    patch_size: Some(2),
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    vae_temporal_scale: None,
                    activation_dtype_width: Some(4),
                },
                "{provider} architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }
    }

    /// The published spatial geometry is the one the request validator enforces: the VAE scale times
    /// the latent packing IS [`crate::SIZE_MULTIPLE`], so neither axis can drift alone.
    #[test]
    fn the_published_spatial_axes_multiply_to_the_enforced_size_multiple() {
        // SC-22667: both factors are the loader's — the decoder config's up-block count and the
        // pack/unpack reshape constant — not literals beside it. Mutation that fails this: a
        // `VAE_SPATIAL_SCALE` / `LATENT_PATCH_SIZE` literal pair in this module that drifts from
        // either loader constant.
        assert_eq!(
            vae_spatial_scale().unwrap() * crate::LATENT_PATCH_SIZE as u32,
            crate::SIZE_MULTIPLE
        );
        assert_eq!(
            crate::LATENT_CHANNELS * crate::LATENT_PATCH_SIZE * crate::LATENT_PATCH_SIZE,
            crate::pipeline::PACKED_TOKEN_WIDTH
        );
    }

    #[test]
    fn static_contract_declares_native_decode_and_attention_only_for_clean_base_routes() {
        for provider in [
            crate::FLUX1_SCHNELL_ID,
            crate::FLUX1_DEV_ID,
            crate::FLUX1_DEV_CONTROL_ID,
        ] {
            let spec = sequential_spec_for(provider);
            let contract = weights_free_memory_strategy_contract(provider, &spec).unwrap();
            assert_eq!(contract.asset_facts, Default::default());
            assert!(contract.conformance_errors().is_empty());
            assert_eq!(
                contract
                    .capability(MemoryStrategy::StagedResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented
            );
            let attention = contract
                .capability(MemoryStrategy::BoundedAttention)
                .unwrap();
            let decode = contract.capability(MemoryStrategy::BoundedDecode).unwrap();
            if provider == crate::FLUX1_DEV_CONTROL_ID {
                assert_eq!(attention.support, MemoryStrategySupport::Missing);
                assert_eq!(decode.support, MemoryStrategySupport::Missing);
            } else {
                assert_eq!(attention.support, MemoryStrategySupport::Implemented);
                assert_eq!(
                    attention.parameters.attention_chunk_sizes,
                    [ATTENTION_CHUNK_SIZE]
                );
                let fixture =
                    registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedAttention)
                        .unwrap()
                        .remove(0);
                assert_eq!(
                    registered_safety_check(&spec, &contract, &fixture.context),
                    MemorySafetyDecision::Accept
                );
                assert_eq!(decode.support, MemoryStrategySupport::Implemented);
                assert_eq!(decode.parameters.decode_tile_edges, DECODE_TILE_EDGES);
                assert_eq!(decode.parameters.decode_overlaps, [DECODE_OVERLAP]);
                let fixture =
                    registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedDecode)
                        .unwrap()
                        .remove(0);
                assert_eq!(
                    registered_safety_check(&spec, &contract, &fixture.context),
                    MemorySafetyDecision::Accept
                );
            }
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
            let fixtures =
                registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
                    .unwrap();
            assert_eq!(fixtures.len(), 1);
            assert_eq!(
                registered_safety_check(&spec, &contract, &fixtures[0].context),
                MemorySafetyDecision::Accept
            );
        }
    }

    #[test]
    fn static_rung4_fixture_is_zero_filesystem_and_requires_structural_eligibility() {
        let eligible = sequential_spec()
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        for provider in [crate::FLUX1_SCHNELL_ID, crate::FLUX1_DEV_ID] {
            let contract = weights_free_memory_strategy_contract(provider, &eligible).unwrap();
            assert_eq!(contract.asset_facts, Default::default());
            assert!(contract.lifecycle.transformer_window_materialization);
            let capability = contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap();
            assert_eq!(capability.support, MemoryStrategySupport::Implemented);
            assert_eq!(
                capability.parameters.transformer_window_sizes,
                [TRANSFORMER_WINDOW_SIZE]
            );
            assert_eq!(
                capability.parameters.transformer_window_components,
                [TransformerComponent::Dit]
            );
            let mut fixture = registered_valid_fixture(
                &eligible,
                &contract,
                MemoryStrategy::BoundedTransformerResidency,
            )
            .unwrap()
            .remove(0);
            let mut scope =
                registered_begin_request(provider, &eligible, &contract, &fixture.context)
                    .unwrap()
                    .unwrap();
            scope.configure_request(&mut fixture.request).unwrap();
            let memory = fixture.request.memory.expect("rung4 request memory");
            assert!(memory.stage_residency);
            assert!(memory.stream_transformer_blocks);
            assert_eq!(
                memory.transformer_window_size,
                Some(TRANSFORMER_WINDOW_SIZE)
            );
            assert_eq!(
                memory.transformer_window_component,
                Some(TransformerComponent::Dit)
            );
            scope
                .materialize_transformer_window(0, TRANSFORMER_WINDOW_SIZE)
                .unwrap();
        }

        let resident = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()))
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        assert_eq!(
            weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &resident)
                .unwrap()
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
    }

    #[test]
    fn explicit_surface_resolver_preserves_matching_prepacked_tier_identity() {
        use mlx_gen::gen_core::MemoryContractSurfaceTier;

        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            let tier = surface.resolved_artifact_tier();
            let expected_quant = match tier {
                MemoryContractSurfaceTier::Bf16 => None,
                MemoryContractSurfaceTier::Q4 => Some(mlx_gen::Quant::Q4),
                MemoryContractSurfaceTier::Q8 => Some(mlx_gen::Quant::Q8),
                MemoryContractSurfaceTier::Nvfp4 | MemoryContractSurfaceTier::Fp8Rowwise => {
                    unreachable!("MLX facts omit NVFP4 and FP8 rowwise")
                }
            };
            for provider in [
                crate::FLUX1_SCHNELL_ID,
                crate::FLUX1_DEV_ID,
                crate::FLUX1_DEV_CONTROL_ID,
            ] {
                let contract = weights_free_memory_surface_contract(provider, &surface).unwrap();
                assert_eq!(surface.spec.quantize, expected_quant, "{provider}");
                assert_eq!(contract.provider_id, provider);
            }

            let mut crossed_selector = surface.selector;
            crossed_selector.tier = match tier {
                MemoryContractSurfaceTier::Bf16 => MemoryContractSurfaceTier::Q4,
                _ => MemoryContractSurfaceTier::Bf16,
            };
            let crossed = mlx_gen::gen_core::MemoryContractSurfaceSpec {
                selector: crossed_selector,
                spec: surface.spec.clone(),
            };
            assert!(weights_free_memory_surface_contract(crate::FLUX1_DEV_ID, &crossed).is_err());
        }
    }

    #[test]
    fn production_rung4_needs_verified_exact_inventory_and_runner_key_stays_pinned() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        write_exact_snapshot(&root, Some(mlx_gen::Quant::Q4));
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let artifact =
            crate::artifact_inventory::verified_stream_inventory(crate::FLUX1_DEV_ID, &spec)
                .unwrap()
                .composite_sha256()
                .to_owned();
        assert_eq!(artifact.len(), 64);
        // sc-22726: the (dev, q4) identity is published for any dev Q4 artifact — the composite
        // pin gates only the real-weight runner, which still refuses this unknown snapshot.
        assert_eq!(
            contract.calibration.as_ref().unwrap().fingerprint,
            MEMORY_CALIBRATION_FINGERPRINT
        );
        assert!(verified_runner_artifact(crate::FLUX1_DEV_ID, &spec).is_err());
        assert!(validate_runner_gate(crate::FLUX1_DEV_ID, &artifact, &contract).is_err());
        assert_eq!(
            contract
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Implemented
        );

        crate::artifact_inventory::write_test_shard(&root, "transformer", Some(mlx_gen::Quant::Q4));
        let sharded = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        // A sharded (non-streamable) artifact loses rung 4, not its (dev, q4) identity: with no
        // pinned inventory the tier is proven header-only across every shard.
        assert!(
            crate::artifact_inventory::verified_stream_inventory(crate::FLUX1_DEV_ID, &spec)
                .is_none()
        );
        assert_eq!(
            sharded.calibration.as_ref().unwrap().fingerprint,
            MEMORY_CALIBRATION_FINGERPRINT
        );
        assert_eq!(
            sharded
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing
        );
        assert!(verified_runner_artifact(crate::FLUX1_DEV_ID, &spec).is_err());
        let resident = spec.clone().with_offload_policy(OffloadPolicy::Resident);
        assert!(verified_runner_artifact(crate::FLUX1_DEV_ID, &resident).is_err());
        // A shard whose header cannot be read leaves the tier unprovable: no identity at all.
        std::fs::write(
            root.join("transformer/model-00003-of-00003.safetensors"),
            [5_u8; 8],
        )
        .unwrap();
        let unreadable = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        assert!(unreadable.calibration.is_none());
    }

    /// The worker's base text-to-image load is `Resident + EagerMaterialization` and the
    /// evidence runner's is `Sequential + DeferredMaterialization`; both are the same artifact.
    fn worker_load_shapes() -> [(OffloadPolicy, mlx_gen::LoadShape); 2] {
        [
            (
                OffloadPolicy::Resident,
                mlx_gen::LoadShape::EagerMaterialization,
            ),
            (
                OffloadPolicy::Sequential,
                mlx_gen::LoadShape::DeferredMaterialization,
            ),
        ]
    }

    /// The (provider, tier) production identity table. The (dev, q4) cell is the retained
    /// `2026-08-03` measured key, byte-identical to what the old exact-inventory gate published.
    const PRODUCTION_IDENTITIES: [(&str, Option<mlx_gen::Quant>, &str); 6] = [
        (
            crate::FLUX1_DEV_ID,
            Some(mlx_gen::Quant::Q4),
            MEMORY_CALIBRATION_FINGERPRINT,
        ),
        (
            crate::FLUX1_DEV_ID,
            Some(mlx_gen::Quant::Q8),
            "flux1-dev-q8-mlx-shared-ladder-v1",
        ),
        (
            crate::FLUX1_DEV_ID,
            None,
            "flux1-dev-bf16-mlx-shared-ladder-v1",
        ),
        (
            crate::FLUX1_SCHNELL_ID,
            Some(mlx_gen::Quant::Q4),
            "flux1-schnell-q4-mlx-shared-ladder-v1",
        ),
        (
            crate::FLUX1_SCHNELL_ID,
            Some(mlx_gen::Quant::Q8),
            "flux1-schnell-q8-mlx-shared-ladder-v1",
        ),
        (
            crate::FLUX1_SCHNELL_ID,
            None,
            "flux1-schnell-bf16-mlx-shared-ladder-v1",
        ),
    ];

    /// sc-22726 (epic sc-22723 E1/E4): every clean schnell/dev base load publishes a production
    /// calibration identity keyed on (provider, tier), for the worker's resident shape as well as
    /// the deferred evidence shape, and the (dev, q4) string is the retained measured key.
    ///
    /// Mutation that fails this: restoring the `composite_sha256 == CALIBRATED_Q4_COMPOSITE_SHA256
    /// && offload_policy == Sequential && load_shape == Deferred` gate — every cell but
    /// (dev, q4, Sequential+Deferred, exact pin) drops to `None`; or making
    /// `production_calibration_identity` return `None` when no inventory was admitted — every
    /// `Resident + EagerMaterialization` cell drops to `None`.
    #[test]
    fn every_clean_base_route_publishes_its_per_tier_identity_for_every_worker_load_shape() {
        let mut published = std::collections::BTreeSet::new();
        for (provider_id, quant, expected) in PRODUCTION_IDENTITIES {
            for (offload_policy, load_shape) in worker_load_shapes() {
                let root_tmp = tempfile::tempdir().unwrap();
                let root = root_tmp.path().to_path_buf();
                write_exact_snapshot(&root, quant);
                let mut spec = LoadSpec::new(WeightsSource::Dir(root))
                    .with_offload_policy(offload_policy)
                    .with_load_shape(load_shape);
                if let Some(quant) = quant {
                    spec = spec.with_quant(quant);
                }
                assert_eq!(
                    production_calibration_fingerprint(provider_id, &spec).as_deref(),
                    Some(expected),
                    "{provider_id} {quant:?} {offload_policy:?} {load_shape:?}"
                );
                let contract = memory_strategy_contract(provider_id, &spec).unwrap();
                // Both artifact bindings are exercised: the deferred shape admits the pinned
                // inventory and takes the tier from its marker, the resident shape has no
                // inventory and proves the tier header-only from the snapshot.
                assert_eq!(
                    crate::artifact_inventory::verified_stream_inventory(provider_id, &spec)
                        .is_some(),
                    offload_policy == OffloadPolicy::Sequential,
                    "{provider_id} {quant:?} {offload_policy:?} {load_shape:?}"
                );
                let identity = contract.calibration.as_ref().unwrap_or_else(|| {
                    panic!("{provider_id} {quant:?} {offload_policy:?} {load_shape:?}: no identity")
                });
                assert_eq!(identity.fingerprint, expected);
                assert_eq!(identity.load_shape, load_shape);
                assert_eq!(contract.load_shape, load_shape);
                assert!(
                    contract.conformance_errors().is_empty(),
                    "{:?}",
                    contract.conformance_errors()
                );
                // The weights-free conformance identity is a synthetic string that never names a
                // production cell, under either registry entry point.
                let fixture = weights_free_memory_strategy_contract(provider_id, &spec).unwrap();
                assert_ne!(fixture.calibration.unwrap().fingerprint, expected);
            }
            published.insert(expected);
        }
        assert_eq!(
            published.len(),
            PRODUCTION_IDENTITIES.len(),
            "two (provider, tier) cells share one identity"
        );
        assert_eq!(
            production_calibration_fingerprint(
                crate::FLUX1_DEV_ID,
                &LoadSpec::new(WeightsSource::Dir("/any".into())).with_quant(mlx_gen::Quant::Q4),
            )
            .as_deref(),
            Some("flux1-dev-q4-mlx-shared-ladder-2026-08-03-v1"),
            "the retained (dev, q4) key must stay byte-identical"
        );
        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            for provider_id in [crate::FLUX1_SCHNELL_ID, crate::FLUX1_DEV_ID] {
                let resolved = weights_free_memory_surface_contract(provider_id, &surface).unwrap();
                let fingerprint = resolved.calibration.unwrap().fingerprint;
                assert!(
                    !published.contains(fingerprint.as_str()),
                    "{provider_id} surface {} resolved to production identity {fingerprint}",
                    surface.selector.id()
                );
            }
        }
    }

    /// sc-22726 review: the tier in the published string is the tier of the artifact on disk.
    /// The (provider, tier) table still answers for the request knob alone, but the production
    /// contract withholds the identity whenever the snapshot's markers and packed content do not
    /// encode `spec.quantize`: a dense snapshot loaded with `quantize = Some(_)` is a runtime
    /// requantization no anchor measured (it used to publish the measured (dev, q4) key), and a
    /// packed snapshot loaded with `quantize = None` or the other packed tier is no shipped load.
    ///
    /// Mutation that fails this: deleting the `artifact_tier != spec.quantize` refusal in
    /// `production_calibration_identity` — every mismatched cell publishes the requested tier's
    /// string.
    #[test]
    fn production_identity_is_withheld_when_the_requested_tier_is_not_the_artifacts_tier() {
        for (artifact, requested) in [
            (None, Some(mlx_gen::Quant::Q4)),
            (None, Some(mlx_gen::Quant::Q8)),
            (Some(mlx_gen::Quant::Q4), None),
            (Some(mlx_gen::Quant::Q4), Some(mlx_gen::Quant::Q8)),
            (Some(mlx_gen::Quant::Q8), Some(mlx_gen::Quant::Q4)),
        ] {
            for provider_id in [crate::FLUX1_SCHNELL_ID, crate::FLUX1_DEV_ID] {
                for (offload_policy, load_shape) in worker_load_shapes() {
                    let root_tmp = tempfile::tempdir().unwrap();
                    let root = root_tmp.path().to_path_buf();
                    write_exact_snapshot(&root, artifact);
                    let mut spec = LoadSpec::new(WeightsSource::Dir(root))
                        .with_offload_policy(offload_policy)
                        .with_load_shape(load_shape);
                    spec.quantize = requested;
                    let label =
                        format!("{provider_id} artifact {artifact:?} requested {requested:?} {offload_policy:?} {load_shape:?}");
                    assert!(
                        production_calibration_fingerprint(provider_id, &spec).is_some(),
                        "{label}: the table answers for the request knob"
                    );
                    assert_eq!(
                        crate::artifact_inventory::resolved_artifact_tier(&spec).unwrap(),
                        artifact,
                        "{label}"
                    );
                    let contract = memory_strategy_contract(provider_id, &spec).unwrap();
                    assert!(
                        contract.calibration.is_none(),
                        "{label}: published {:?}",
                        contract.calibration
                    );
                }
            }
        }
    }

    /// sc-22726 review: the measured-geometry envelope clause is keyed on the runner's
    /// `Sequential + DeferredMaterialization` shape, the only shape the 2026-08-03 (dev, q4)
    /// evidence was captured on. A `Resident + EagerMaterialization` dev-q4 contract carries the
    /// same string but binds a resident anchor recorded at the catalog's geometry, so a
    /// `Calibrated` optimized request at that geometry is admitted, while the deferred contract
    /// still refuses it.
    ///
    /// Mutation that fails this: dropping the `identity.load_shape == DeferredMaterialization`
    /// conjunct from the clause in `safety_check` — the resident contract refuses 1280x720.
    #[test]
    fn resident_dev_q4_contract_admits_calibrated_optimized_requests_off_the_runner_geometry() {
        for (offload_policy, load_shape) in worker_load_shapes() {
            let root_tmp = tempfile::tempdir().unwrap();
            let root = root_tmp.path().to_path_buf();
            write_exact_snapshot(&root, Some(mlx_gen::Quant::Q4));
            let spec = LoadSpec::new(WeightsSource::Dir(root))
                .with_offload_policy(offload_policy)
                .with_load_shape(load_shape)
                .with_quant(mlx_gen::Quant::Q4);
            let contract = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
            assert_eq!(
                contract.calibration.as_ref().unwrap().fingerprint,
                MEMORY_CALIBRATION_FINGERPRINT
            );
            let tier = mlx_gen::request_scope::loaded_tier(&spec);
            let mut context = route_context(&contract, MemoryStrategy::BoundedAttention, tier);
            context.optimization_authority = MemoryOptimizationAuthority::Calibrated;
            assert_eq!(
                registered_safety_check(&spec, &contract, &context),
                MemorySafetyDecision::Accept,
                "{offload_policy:?} {load_shape:?} at the runner geometry"
            );
            context.geometry.width = 1280;
            context.geometry.height = 720;
            let decision = registered_safety_check(&spec, &contract, &context);
            if load_shape == mlx_gen::LoadShape::DeferredMaterialization {
                assert!(
                    matches!(decision, MemorySafetyDecision::Reject { .. }),
                    "the deferred runner shape is held to its measured 1024x1024 cell"
                );
            } else {
                assert_eq!(
                    decision,
                    MemorySafetyDecision::Accept,
                    "the resident shape is not held to the deferred runner's geometry"
                );
            }
        }
    }

    /// The identity is withheld only where there is no measurable base cell: an overlay on the
    /// route, the control provider, a non-bf16 execution precision, or a foreign tier.
    #[test]
    fn production_identity_is_withheld_only_for_routes_without_a_base_cell() {
        let base = LoadSpec::new(WeightsSource::Dir("/any".into())).with_quant(mlx_gen::Quant::Q4);
        assert!(has_base_cell(crate::FLUX1_DEV_ID, &base));
        assert!(production_calibration_fingerprint(crate::FLUX1_DEV_ID, &base).is_some());
        assert!(!has_base_cell(crate::FLUX1_DEV_CONTROL_ID, &base));
        assert!(production_calibration_fingerprint(crate::FLUX1_DEV_CONTROL_ID, &base).is_none());
        assert!(!has_base_cell("flux1_unknown", &base));
        assert!(production_calibration_fingerprint("flux1_unknown", &base).is_none());
        let mut adapters = base.clone();
        adapters.adapters.push(mlx_gen::AdapterSpec::new(
            "/adapter.safetensors".into(),
            1.0,
            mlx_gen::AdapterKind::Lora,
        ));
        let mut control = base.clone();
        control.control = Some(WeightsSource::File("/control.safetensors".into()));
        let mut ip_adapter = base.clone();
        ip_adapter.ip_adapter = Some(WeightsSource::Dir("/ip".into()));
        let mut external_te = base.clone();
        external_te.text_encoder = Some(WeightsSource::Dir("/te".into()));
        let mut fp32 = base.clone();
        fp32.precision = mlx_gen::Precision::Fp32;
        let nvfp4 = base.with_quant(mlx_gen::Quant::Nvfp4);
        for (label, spec) in [
            ("adapters", adapters),
            ("control", control),
            ("ip-adapter", ip_adapter),
            ("external-text-encoder", external_te),
            ("fp32", fp32),
            ("nvfp4", nvfp4),
        ] {
            assert!(
                !has_base_cell(crate::FLUX1_DEV_ID, &spec),
                "{label} has no base cell"
            );
            assert!(
                production_calibration_fingerprint(crate::FLUX1_DEV_ID, &spec).is_none(),
                "{label} must not publish a base-cell identity"
            );
        }
    }

    #[test]
    fn calibrated_contract_admits_only_the_measured_geometry_and_runner_key() {
        let spec = LoadSpec::new(WeightsSource::Dir("/exact-q4".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let mut contract =
            weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            MEMORY_CALIBRATION_FINGERPRINT,
            spec.load_shape,
        ));
        validate_runner_gate(
            crate::FLUX1_DEV_ID,
            CALIBRATED_Q4_COMPOSITE_SHA256,
            &contract,
        )
        .unwrap();
        assert!(validate_runner_gate(crate::FLUX1_DEV_ID, "stale", &contract).is_err());

        let context = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .remove(0)
        .context;
        assert_eq!(
            registered_safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
        for mutation in 0..6 {
            let mut changed = context.clone();
            match mutation {
                0 => changed.geometry.width = 768,
                1 => changed.geometry.height = 768,
                2 => changed.geometry.batch = 2,
                3 => changed.geometry.frames = 2,
                4 => changed.geometry.reference_count = 1,
                _ => changed.mode = MemoryMode::Edit,
            }
            assert!(matches!(
                registered_safety_check(&spec, &contract, &changed),
                MemorySafetyDecision::Reject { .. }
            ));
        }

        let mut resident = context;
        resident.selection.strategy = MemoryStrategy::Resident;
        resident.selection.parameters = Default::default();
        resident.geometry.width = 768;
        resident.geometry.height = 768;
        assert_eq!(
            registered_safety_check(&spec, &contract, &resident),
            MemorySafetyDecision::Accept,
            "the optimized exact-geometry calibration must not constrain Resident requests"
        );
    }

    /// The exact geometries `config/manifests/builtin.models.jsonc` advertises for `flux_dev`
    /// (`limits.resolutions`). Only `1024x1024` is the measured cell; the other three are shipped,
    /// product-legal geometries the calibrated-geometry envelope clause used to refuse outright.
    const MANIFEST_RESOLUTIONS: [(u32, u32); 4] =
        [(768, 768), (1024, 1024), (1280, 720), (720, 1280)];

    /// `flux_dev`'s manifest `limits.count`. SceneWorks pins the provider-facing `batch` to one
    /// forward pass today, but the gate is a provider-owned seam and any caller may set it, so the
    /// degrade is proven across the full advertised count axis rather than at the worker's current
    /// pin.
    const MANIFEST_COUNTS: [u32; 3] = [1, 2, 4];

    fn calibrated_q4_contract(spec: &LoadSpec) -> MemoryProviderContract {
        let mut contract =
            weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, spec).unwrap();
        contract.calibration = Some(MemoryCalibrationIdentity::new(
            MEMORY_CALIBRATION_FINGERPRINT,
            spec.load_shape,
        ));
        contract
    }

    fn t2i_route() -> mlx_gen::gen_core::MemoryBehaviorRoute {
        mlx_gen::gen_core::MemoryBehaviorRoute {
            mode: MemoryMode::TextToImage,
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        }
    }

    fn route_context(
        contract: &MemoryProviderContract,
        strategy: MemoryStrategy,
        tier: MemoryNumericTier,
    ) -> MemoryRunContext {
        mlx_gen::gen_core::standard_memory_behavior_context(contract, strategy, tier, t2i_route())
            .unwrap()
    }

    /// sc-20569 twin (mlx-gen-flux): every geometry/count `flux_dev` advertises off the measured
    /// 1024x1024/batch-1/frame-1 cell used to be refused unconditionally by the calibrated-geometry
    /// envelope clause whenever an optimized rung was selected, regardless of authority. A context
    /// that does NOT claim measured evidence — `AdmissionPath::Legacy` in the SceneWorks fit gate,
    /// whether it synthesized an estimate ladder or froze to the resident baseline — must be
    /// ADMITTED at every manifest-declared geometry and count, and must be able to open a request
    /// scope.
    #[test]
    fn every_manifest_geometry_and_count_degrades_to_legacy_admission() {
        let spec = LoadSpec::new(WeightsSource::Dir("/exact-q4".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = calibrated_q4_contract(&spec);
        let tier = mlx_gen::request_scope::loaded_tier(&spec);

        let mut admitted = 0;
        for (width, height) in MANIFEST_RESOLUTIONS {
            for batch in MANIFEST_COUNTS {
                for (authority, strategy) in [
                    (
                        MemoryOptimizationAuthority::Estimated,
                        MemoryStrategy::BoundedAttention,
                    ),
                    (
                        MemoryOptimizationAuthority::Estimated,
                        MemoryStrategy::BoundedTransformerResidency,
                    ),
                    (
                        MemoryOptimizationAuthority::Resident,
                        MemoryStrategy::Resident,
                    ),
                ] {
                    let label =
                        format!("{width}x{height} batch {batch} {authority:?}/{strategy:?}");
                    let mut context = route_context(&contract, strategy, tier);
                    context.optimization_authority = authority;
                    context.geometry.width = width;
                    context.geometry.height = height;
                    context.geometry.batch = batch;
                    assert_eq!(
                        registered_safety_check(&spec, &contract, &context),
                        MemorySafetyDecision::Accept,
                        "{label}"
                    );
                    assert!(
                        begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &context)
                            .unwrap_or_else(|error| panic!("{label}: {error}"))
                            .is_some(),
                        "{label}"
                    );
                    admitted += 1;
                }
            }
        }
        assert_eq!(
            admitted,
            MANIFEST_RESOLUTIONS.len() * MANIFEST_COUNTS.len() * 3,
            "four manifest resolutions x three counts x three legacy dispositions"
        );
    }

    /// The degrade must not weaken the STRUCTURAL refusals. No amount of estimate authority makes a
    /// clean `flux_dev` load answer a mismatched mode, admit PiD it never loaded, or run a
    /// multi-phase trajectory. Each axis is mutated on its own so every guard is asked its own
    /// question.
    #[test]
    fn structural_refusals_are_not_weakened_by_the_legacy_degrade() {
        let spec = LoadSpec::new(WeightsSource::Dir("/exact-q4".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = calibrated_q4_contract(&spec);
        let tier = mlx_gen::request_scope::loaded_tier(&spec);
        let mut legacy = route_context(&contract, MemoryStrategy::BoundedAttention, tier);
        legacy.optimization_authority = MemoryOptimizationAuthority::Estimated;
        // The unmutated legacy context is admitted, so each rejection below is attributable to the
        // one axis it mutates.
        assert_eq!(
            registered_safety_check(&spec, &contract, &legacy),
            MemorySafetyDecision::Accept
        );

        let mut wrong_mode = legacy.clone();
        wrong_mode.mode = MemoryMode::Edit;
        let mut wrong_reference = legacy.clone();
        wrong_reference.geometry.reference_count = 1;
        wrong_reference.has_reference = true;
        let mut use_pid = legacy.clone();
        use_pid.use_pid = true;
        let mut has_phases = legacy.clone();
        has_phases.has_phases = true;
        for (label, context, needle) in [
            (
                "wrong_mode",
                wrong_mode,
                "does not match the loaded mode/overlay",
            ),
            (
                "wrong_reference",
                wrong_reference,
                "does not match the loaded mode/overlay",
            ),
            (
                "use_pid",
                use_pid,
                "PiD was requested without a loaded PiD overlay",
            ),
            (
                "has_phases",
                has_phases,
                "FLUX.1 memory routes are single-phase",
            ),
        ] {
            assert!(
                matches!(
                    registered_safety_check(&spec, &contract, &context),
                    MemorySafetyDecision::Reject { reason } if reason.contains(needle)
                ),
                "{label}: structural refusal must survive the legacy degrade"
            );
            assert!(
                begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &context).is_err(),
                "{label}"
            );
        }
    }

    /// sc-20569 twin secondary: `begin_request` used to double-stringify a route-gate refusal —
    /// `standard_memory_strategy_safety_check` renders the route gate's error into
    /// `MemorySafetyDecision::Reject` once (`error.to_string()`), and `begin_request_with_cleanup`
    /// typed that already-rendered string as `Unsupported` again, printing
    /// `unsupported: unsupported: flux1_dev: …`. Exactly one prefix must reach the caller.
    #[test]
    fn a_route_refusal_surfaces_the_unsupported_prefix_exactly_once() {
        let spec = LoadSpec::new(WeightsSource::Dir("/exact-q4".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = calibrated_q4_contract(&spec);
        let tier = mlx_gen::request_scope::loaded_tier(&spec);
        let mut context = route_context(&contract, MemoryStrategy::BoundedAttention, tier);
        context.geometry.width = 768;
        context.geometry.height = 768;
        let error = match begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &context) {
            Ok(_) => panic!("a measured claim off the campaign cell must still refuse"),
            Err(error) => error.to_string(),
        };
        assert_eq!(
            error.matches("unsupported: ").count(),
            1,
            "the rendered refusal must carry one `unsupported: ` prefix: {error}"
        );
        assert!(
            error.starts_with(&format!("unsupported: {}: ", crate::FLUX1_DEV_ID)),
            "{error}"
        );
    }

    #[test]
    fn request_scope_configures_only_the_declared_attention_budget() {
        let spec = sequential_spec();
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedAttention)
                .unwrap()
                .remove(0);
        let mut scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
        scope.configure_request(&mut fixture.request).unwrap();
        let memory = fixture.request.memory.expect("bounded request memory");
        assert!(memory.chunk_attention);
        assert_eq!(memory.attention_chunk_size, Some(ATTENTION_CHUNK_SIZE));
        scope.configure_attention(ATTENTION_CHUNK_SIZE).unwrap();
        assert!(scope.configure_attention(ATTENTION_CHUNK_SIZE - 1).is_err());
    }

    #[test]
    fn request_scope_configures_only_native_decode_geometry() {
        let spec = sequential_spec();
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .remove(0);
        let mut scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
        scope.configure_request(&mut fixture.request).unwrap();
        let memory = fixture.request.memory.expect("bounded request memory");
        assert!(memory.tile_vae_decode);
        let edge = memory.decode_tile_edge.expect("selected native edge");
        let overlap = memory.decode_overlap.expect("selected native overlap");
        scope
            .configure_decode(edge, overlap, fixture.context.geometry)
            .unwrap();
        assert!(scope
            .configure_decode(edge + 1, overlap, fixture.context.geometry)
            .is_err());
        assert!(scope
            .configure_decode(edge, overlap + 1, fixture.context.geometry)
            .is_err());
    }

    #[test]
    fn native_and_pid_decode_routes_are_disjoint_and_checked() {
        let routes = decode_routes(crate::FLUX1_DEV_ID).unwrap();
        assert_eq!(routes.native_edges(), DECODE_TILE_EDGES);
        routes
            .validate(false, Some(DECODE_TILE_EDGE), Some(DECODE_OVERLAP))
            .unwrap();
        assert!(routes
            .validate(false, Some(448), Some(DECODE_OVERLAP))
            .is_err());
        assert!(routes
            .validate(true, Some(DECODE_TILE_EDGE), Some(DECODE_OVERLAP))
            .is_err());
        let pid_edge = mlx_gen_pid::DecodeRoutes::pid_edges()[0];
        let pid_overlap = mlx_gen_pid::DecodeRoutes::pid_overlap();
        routes
            .validate(true, Some(pid_edge), Some(pid_overlap))
            .unwrap();
        assert!(routes
            .validate(false, Some(pid_edge), Some(pid_overlap))
            .is_err());
    }

    #[test]
    fn decode_tiling_is_request_local_exact_and_cancellable() {
        assert!(decode_tiling(&GenerationRequest::default())
            .unwrap()
            .is_none());
        let selected = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                tile_vae_decode: true,
                decode_tile_edge: Some(640),
                decode_overlap: Some(DECODE_OVERLAP),
                ..Default::default()
            }),
            ..Default::default()
        };
        let tiling = decode_tiling(&selected).unwrap().unwrap();
        let spatial = tiling.spatial.expect("spatial-only plan");
        assert_eq!(spatial.tile_px, 640);
        assert_eq!(spatial.overlap_px, DECODE_OVERLAP as i32);
        assert!(tiling.temporal.is_none());

        let canceled = selected.clone();
        canceled.cancel.cancel();
        assert!(matches!(
            decode_tiling(&canceled),
            Err(mlx_gen::Error::Canceled)
        ));
        assert!(decode_tiling(&GenerationRequest::default())
            .unwrap()
            .is_none());
    }

    #[test]
    fn decode_fault_is_authorized_phase_exact_and_request_local() {
        let mut memory = mlx_gen::gen_core::GenerationMemory::default();
        memory.authorize_calibration_fault(MemoryPhase::Decode);
        let injected = GenerationRequest {
            memory: Some(memory),
            ..Default::default()
        };
        assert!(calibration_fault(&injected, MemoryPhase::Denoise, crate::FLUX1_DEV_ID).is_ok());
        let error = calibration_fault(&injected, MemoryPhase::Decode, crate::FLUX1_DEV_ID)
            .unwrap_err()
            .to_string();
        assert!(error.contains(crate::FLUX1_DEV_ID));
        assert!(error.contains("Decode"));
        assert!(calibration_fault(
            &GenerationRequest::default(),
            MemoryPhase::Decode,
            crate::FLUX1_DEV_ID
        )
        .is_ok());
    }

    #[test]
    fn decode_error_finishes_scope_and_a_fresh_request_can_follow() {
        let spec = sequential_spec();
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .remove(0);
        let open = || {
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap()
        };

        let mut failed = open();
        failed
            .finish(mlx_gen::gen_core::MemoryRunOutcome::Error {
                message: "injected decode fault".into(),
            })
            .unwrap();
        assert!(failed
            .configure_decode(DECODE_TILE_EDGE, DECODE_OVERLAP, fixture.context.geometry)
            .is_err());

        let mut follow_up = open();
        follow_up
            .configure_decode(DECODE_TILE_EDGE, DECODE_OVERLAP, fixture.context.geometry)
            .unwrap();
        follow_up
            .finish(mlx_gen::gen_core::MemoryRunOutcome::Complete)
            .unwrap();
    }

    #[test]
    fn attention_plan_is_request_local_and_unselected_is_exactly_unbounded() {
        let plain = GenerationRequest::default();
        let plan = attention_plan(&plain);
        assert_eq!(plan.budget, AttentionBudget::UNBOUNDED);
        assert!(plan.cancel.is_none());

        let selected = GenerationRequest {
            memory: Some(mlx_gen::gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(ATTENTION_CHUNK_SIZE),
                ..Default::default()
            }),
            ..Default::default()
        };
        let plan = attention_plan(&selected);
        assert_eq!(plan.budget, AttentionBudget::CONSTRAINED);
        assert!(plan.cancel.is_some());

        let follow_up = GenerationRequest::default();
        assert_eq!(
            attention_plan(&follow_up).budget,
            AttentionBudget::UNBOUNDED
        );
        assert!(attention_plan(&follow_up).cancel.is_none());
    }

    #[test]
    fn every_supported_base_overlay_keeps_upper_rungs_missing() {
        let cases = [
            {
                let mut spec = sequential_spec();
                spec.adapters.push(mlx_gen::AdapterSpec::new(
                    "/adapter.safetensors".into(),
                    1.0,
                    mlx_gen::AdapterKind::Lora,
                ));
                spec
            },
            {
                let mut spec = sequential_spec();
                spec.ip_adapter = Some(WeightsSource::Dir("/ip".into()));
                spec
            },
            sequential_spec().with_pid(
                WeightsSource::File("/pid.safetensors".into()),
                WeightsSource::Dir("/gemma".into()),
            ),
        ];
        for spec in cases {
            let contract =
                weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedAttention)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedDecode)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
            assert!(!contract.lifecycle.decode_tiling);
            assert!(!contract.lifecycle.attention_chunking);
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
        }
    }

    #[test]
    fn load_contract_rejects_every_unsupported_provider_source_and_component_axis() {
        let mut cases = Vec::new();
        cases.push(("unknown", sequential_spec()));
        cases.push((
            crate::FLUX1_DEV_ID,
            LoadSpec::new(WeightsSource::File("/weights.safetensors".into()))
                .with_offload_policy(OffloadPolicy::Sequential),
        ));
        let mut fp32 = sequential_spec();
        fp32.precision = mlx_gen::Precision::Fp32;
        cases.push((crate::FLUX1_DEV_ID, fp32));
        cases.push((
            crate::FLUX1_DEV_ID,
            sequential_spec().with_quant(mlx_gen::Quant::Nvfp4),
        ));
        let mut control_on_base = sequential_spec();
        control_on_base.control = Some(WeightsSource::File("/control.safetensors".into()));
        cases.push((crate::FLUX1_DEV_ID, control_on_base));
        let mut extra_control = sequential_spec();
        extra_control
            .extra_controls
            .push(WeightsSource::File("/extra.safetensors".into()));
        cases.push((crate::FLUX1_DEV_ID, extra_control));
        let mut identity = sequential_spec();
        identity.identity = Some(Default::default());
        cases.push((crate::FLUX1_DEV_ID, identity));
        let mut text_encoder = sequential_spec();
        text_encoder.text_encoder = Some(WeightsSource::Dir("/external-text".into()));
        cases.push((crate::FLUX1_DEV_ID, text_encoder));
        let mut component = sequential_spec();
        component.components.insert(
            "unknown".to_owned(),
            WeightsSource::File("/unknown.safetensors".into()),
        );
        cases.push((crate::FLUX1_DEV_ID, component));
        assert!(memory_strategy_contract(crate::FLUX1_DEV_CONTROL_ID, &sequential_spec()).is_err());
        let mut control_ip = sequential_spec_for(crate::FLUX1_DEV_CONTROL_ID);
        control_ip.ip_adapter = Some(WeightsSource::Dir("/ip".into()));
        cases.push((crate::FLUX1_DEV_CONTROL_ID, control_ip));
        let control_pid = sequential_spec_for(crate::FLUX1_DEV_CONTROL_ID).with_pid(
            WeightsSource::File("/pid.safetensors".into()),
            WeightsSource::Dir("/gemma".into()),
        );
        cases.push((crate::FLUX1_DEV_CONTROL_ID, control_pid));

        for (provider, spec) in cases {
            assert!(weights_free_memory_strategy_contract(provider, &spec).is_err());
        }
    }

    #[test]
    fn route_tier_overlay_and_load_shape_are_fail_closed() {
        let mut spec = sequential_spec();
        spec.adapters.push(mlx_gen::AdapterSpec::new(
            "/adapter.safetensors".into(),
            1.0,
            mlx_gen::AdapterKind::Lora,
        ));
        spec.ip_adapter = Some(WeightsSource::Dir("/ip".into()));
        spec = spec.with_pid(
            WeightsSource::File("/pid.safetensors".into()),
            WeightsSource::Dir("/gemma".into()),
        );
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut context =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
                .unwrap()
                .remove(0)
                .context;
        assert_eq!(
            registered_safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        );
        for mutation in 0..6 {
            let mut changed = context.clone();
            match mutation {
                0 => changed.overlay = Some("different".to_owned()),
                1 => changed.geometry.reference_count = 0,
                2 => changed.selection.tier.precision = mlx_gen::Precision::Fp32,
                3 => {
                    changed.load_shape = mlx_gen::LoadShape::DeferredMaterialization;
                }
                4 => changed.mode = MemoryMode::TextToImage,
                _ => changed.has_phases = true,
            }
            assert!(matches!(
                registered_safety_check(&spec, &contract, &changed),
                MemorySafetyDecision::Reject { .. }
            ));
        }
        let mut native_request = context.clone();
        native_request.use_pid = false;
        assert_eq!(
            registered_safety_check(&spec, &contract, &native_request),
            MemorySafetyDecision::Accept,
            "a loaded PiD overlay is optional per request"
        );
        let spec_without_pid = sequential_spec();
        let contract_without_pid =
            weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec_without_pid).unwrap();
        let mut impossible_pid = registered_valid_fixture(
            &spec_without_pid,
            &contract_without_pid,
            MemoryStrategy::StagedResidency,
        )
        .unwrap()
        .remove(0)
        .context;
        impossible_pid.use_pid = true;
        assert!(matches!(
            registered_safety_check(&spec_without_pid, &contract_without_pid, &impossible_pid),
            MemorySafetyDecision::Reject { .. }
        ));
        let mut scope = registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &context)
            .unwrap()
            .unwrap();
        let mut request =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::StagedResidency)
                .unwrap()
                .remove(0)
                .request;
        scope.configure_request(&mut request).unwrap();
        assert!(request.memory.unwrap().stage_residency);
        context.calibration_fingerprint.push_str("-stale");
        assert!(matches!(
            registered_safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn production_contract_rejects_the_static_conformance_context() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        for component in ["text_encoder", "text_encoder_2", "transformer", "vae"] {
            std::fs::create_dir_all(root.join(component)).unwrap();
        }
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(OffloadPolicy::Sequential);
        let runtime = memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        // sc-22726: these components are not header-readable, so no tier can be proven against
        // the artifact and the production contract publishes no identity.
        assert!(runtime.calibration.is_none());
        let fixture = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let context = registered_valid_fixture(&spec, &fixture, MemoryStrategy::StagedResidency)
            .unwrap()
            .remove(0)
            .context;
        assert!(matches!(
            registered_safety_check(&spec, &runtime, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn sw_7216_mlx_flux1_registered_safety_check_and_configure_request_enforce_low_res_transition_pricing(
    ) {
        let spec = sequential_spec()
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .remove(0);
        fixture.context.predicted_peak_bytes =
            mlx_gen::gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES;
        fixture.request.prompt = "sw-7216 mlx admission pricing".to_owned();
        fixture.request.width = 1024;
        fixture.request.height = 1024;
        fixture.request.steps = Some(8);
        fixture.request.features.low_res_start =
            Some(mlx_gen::gen_core::LowResStartSpec::new(4, Some(0.5)));

        let plan = crate::model::compile_trajectory_for(
            crate::config::FluxVariant::Dev,
            &crate::model::descriptor_dev(),
            &fixture.request,
        )
        .unwrap();
        let low_res = *plan.low_res_start().expect("low_res_start resolved");
        let basis = mlx_gen::gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES;

        // 1. Exact fit at 17,655,793,562 B admits through registered_safety_check and configure_request:
        let mut exact_ctx = fixture.context.clone().with_low_res_start_plan(low_res);
        exact_ctx.budget = mlx_gen::gen_core::MemoryBudget {
            total_bytes: mlx_gen::gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            registered_safety_check(&spec, &contract, &exact_ctx),
            MemorySafetyDecision::Accept
        );
        let mut exact_scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &exact_ctx)
                .unwrap()
                .unwrap();
        let mut exact_req = fixture.request.clone();
        exact_scope.configure_request(&mut exact_req).unwrap();

        // 2. One byte under (17,655,793,561 B): ordinary T2I admits, low_res_start refuses at both
        // registered_safety_check and configure_request:
        let mut one_under_t2i_ctx = fixture.context.clone();
        one_under_t2i_ctx.budget = mlx_gen::gen_core::MemoryBudget {
            total_bytes: mlx_gen::gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES
                - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            registered_safety_check(&spec, &contract, &one_under_t2i_ctx),
            MemorySafetyDecision::Accept
        );
        let one_under_low_res_ctx = one_under_t2i_ctx.clone().with_low_res_start_plan(low_res);
        assert!(matches!(
            registered_safety_check(&spec, &contract, &one_under_low_res_ctx),
            MemorySafetyDecision::Reject { ref reason } if reason.contains("17655793562 B exceeds effective budget 17655793561 B by 1 B")
        ));
        let mut one_under_scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &one_under_t2i_ctx)
                .unwrap()
                .unwrap();
        let mut ordinary_req = fixture.request.clone();
        ordinary_req.features.low_res_start = None;
        one_under_scope
            .configure_request(&mut ordinary_req)
            .expect("ordinary T2I configure_request must succeed");
        let mut low_res_req = fixture.request.clone();
        let err = one_under_scope
            .configure_request(&mut low_res_req)
            .expect_err("configure_request must refuse 1-byte-under low_res_start transition");
        assert!(
            err.to_string()
                .contains("17655793562 B exceeds effective budget 17655793561 B by 1 B"),
            "unexpected error: {err}"
        );

        // 3. UnqualifiedRealEvidence posture: ordinary T2I admits, low_res_start refuses fail-closed,
        // even after evidence_revision is overwritten (as in iOS admission):
        let mut unqualified_ctx = fixture.context.clone().with_low_res_start_posture(
            basis,
            mlx_gen::gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        );
        unqualified_ctx.evidence_revision = "ios-device-anchor:rewritten-revision".to_owned();
        unqualified_ctx.budget = mlx_gen::gen_core::MemoryBudget {
            total_bytes: 24 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            registered_safety_check(&spec, &contract, &unqualified_ctx),
            MemorySafetyDecision::Accept
        );
        let mut unqualified_scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &unqualified_ctx)
                .unwrap()
                .unwrap();
        let mut ordinary_req = fixture.request.clone();
        ordinary_req.features.low_res_start = None;
        unqualified_scope
            .configure_request(&mut ordinary_req)
            .expect("ordinary T2I under UnqualifiedRealEvidence must succeed");
        let mut low_res_req = fixture.request.clone();
        let err = unqualified_scope
            .configure_request(&mut low_res_req)
            .expect_err("low_res_start under UnqualifiedRealEvidence must refuse fail-closed");
        assert!(
            err.to_string()
                .contains("low_res_start refused fail-closed before load"),
            "unexpected error: {err}"
        );

        // 4. Posture-only context (`plan: None`) on an ordinary control-conditioned route
        // (`FLUX1_DEV_CONTROL_ID`) is accepted by safety_check and configure_request when the
        // request is ordinary, and refused only when a plan is attached or the request enables
        // low_res_start:
        let control_spec = spec.clone().with_control(mlx_gen::WeightsSource::File(
            "/tmp/flux-control.safetensors".into(),
        ));
        let control_contract =
            weights_free_memory_strategy_contract(crate::FLUX1_DEV_CONTROL_ID, &control_spec)
                .unwrap();
        let mut control_fixture = registered_valid_fixture(
            &control_spec,
            &control_contract,
            MemoryStrategy::StagedResidency,
        )
        .unwrap()
        .remove(0);
        control_fixture.context = control_fixture.context.with_low_res_start_posture(
            basis,
            mlx_gen::gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        );
        assert_eq!(
            registered_safety_check(&control_spec, &control_contract, &control_fixture.context),
            MemorySafetyDecision::Accept,
            "ordinary control-conditioned context with posture-only attachment must pass safety_check"
        );
        let mut control_scope = registered_begin_request(
            crate::FLUX1_DEV_CONTROL_ID,
            &control_spec,
            &control_contract,
            &control_fixture.context,
        )
        .unwrap()
        .unwrap();
        let mut ordinary_control_req = control_fixture.request.clone();
        control_scope
            .configure_request(&mut ordinary_control_req)
            .expect(
                "ordinary control request with posture-only context must pass configure_request",
            );
        let mut low_res_control_req = control_fixture.request.clone();
        low_res_control_req.features.low_res_start =
            Some(mlx_gen::gen_core::LowResStartSpec::new(4, Some(0.5)));
        let control_err = control_scope
            .configure_request(&mut low_res_control_req)
            .expect_err(
                "control request enabling low_res_start must be refused at configure_request",
            );
        assert!(
            control_err
                .to_string()
                .contains("low_res_start is only supported on base FLUX.1 routes"),
            "unexpected error: {control_err}"
        );
        let plan_attached_control_ctx = control_fixture
            .context
            .clone()
            .with_low_res_start_plan(low_res);
        assert!(matches!(
            registered_safety_check(
                &control_spec,
                &control_contract,
                &plan_attached_control_ctx
            ),
            MemorySafetyDecision::Reject { ref reason }
                if reason.contains("low_res_start is only supported on base FLUX.1 routes")
        ));
    }
}

/// sc-27307: every published production calibration fingerprint, byte for byte, so moving the
/// spelling onto the shared `MemoryFingerprintTable` cannot restamp a record.
#[cfg(test)]
mod sc27307_fingerprint_pins {
    use super::*;

    #[test]
    fn every_fingerprint_cell_is_pinned() {
        let base = LoadSpec::new(mlx_gen::WeightsSource::Dir("/sc27307-flux-pin".into()));
        let q4 = base.clone().with_quant(mlx_gen::Quant::Q4);
        let q8 = base.clone().with_quant(mlx_gen::Quant::Q8);
        for (provider, spec, expected) in [
            (
                crate::FLUX1_DEV_ID,
                &base,
                Some("flux1-dev-bf16-mlx-shared-ladder-v1"),
            ),
            (
                crate::FLUX1_DEV_ID,
                &q4,
                Some("flux1-dev-q4-mlx-shared-ladder-2026-08-03-v1"),
            ),
            (
                crate::FLUX1_DEV_ID,
                &q8,
                Some("flux1-dev-q8-mlx-shared-ladder-v1"),
            ),
            (
                crate::FLUX1_SCHNELL_ID,
                &base,
                Some("flux1-schnell-bf16-mlx-shared-ladder-v1"),
            ),
            (
                crate::FLUX1_SCHNELL_ID,
                &q4,
                Some("flux1-schnell-q4-mlx-shared-ladder-v1"),
            ),
            (
                crate::FLUX1_SCHNELL_ID,
                &q8,
                Some("flux1-schnell-q8-mlx-shared-ladder-v1"),
            ),
            (crate::FLUX1_DEV_CONTROL_ID, &q4, None),
            ("flux1_unknown", &q4, None),
        ] {
            assert_eq!(
                production_calibration_fingerprint(provider, spec).as_deref(),
                expected,
                "{provider}"
            );
        }
        let nvfp4 = base.clone().with_quant(mlx_gen::Quant::Nvfp4);
        assert_eq!(
            production_calibration_fingerprint(crate::FLUX1_DEV_ID, &nvfp4),
            None
        );
    }

    #[test]
    fn sw_7014_mlx_flux1_prepare_execution_lifetimes_domains_and_conformance() {
        use mlx_gen::gen_core::{
            render::RenderPhaseIdentity, CfgBatching, ComponentResidencyPolicy, FfnChunk,
            GenerationMemory, GraphEvalCadence, MemoryRunOutcome, PhaseObserver, PrefixKvCacheMode,
            ResidencyPhaseKind,
        };

        for provider in [
            crate::FLUX1_SCHNELL_ID,
            crate::FLUX1_DEV_ID,
            crate::FLUX1_DEV_CONTROL_ID,
        ] {
            let lifetimes = flux_component_lifetimes(provider).unwrap();
            assert!(lifetimes.drop_after_prompt_encode());
            assert!(!lifetimes.shed_dit_before_decode());
            assert_eq!(
                lifetimes.policy_for("clip_l"),
                Some(ComponentResidencyPolicy::DropAfterPhase(
                    ResidencyPhaseKind::PromptEncode
                ))
            );
            assert_eq!(
                lifetimes.policy_for("t5_xxl"),
                Some(ComponentResidencyPolicy::DropAfterPhase(
                    ResidencyPhaseKind::PromptEncode
                ))
            );
            assert_eq!(
                lifetimes.policy_for("flux1_mmdit"),
                Some(ComponentResidencyPolicy::ReloadPerRequest)
            );
            assert_eq!(
                lifetimes.policy_for("flux1_ae"),
                Some(ComponentResidencyPolicy::ReloadPerRequest)
            );
        }

        let spec = LoadSpec::new(mlx_gen::WeightsSource::Dir("/nonexistent".into()))
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(mlx_gen::LoadShape::DeferredMaterialization)
            .with_quant(mlx_gen::Quant::Q4);
        let contract = weights_free_memory_strategy_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .remove(0);

        let cadence = GraphEvalCadence::new(2).unwrap();
        let ffn_chunk = FfnChunk::new(4).unwrap();
        fixture.request.memory = Some(GenerationMemory {
            graph_eval_cadence: Some(cadence),
            ffn_chunk: Some(ffn_chunk),
            cfg_batching: Some(CfgBatching::Sequential),
            prefix_kv_cache: Some(PrefixKvCacheMode::Cached),
            ..Default::default()
        });

        let mut handle =
            registered_prepare_execution(crate::FLUX1_DEV_ID, &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
        handle.apply_to_request(&mut fixture.request).unwrap();
        handle
            .validate_admitted_request(&fixture.request)
            .expect("merged request preserves independent execution_domains");
        let merged = fixture.request.memory.unwrap();
        assert!(merged.stage_residency);
        assert!(merged.stream_transformer_blocks);
        assert_eq!(merged.graph_eval_cadence, Some(cadence));
        assert_eq!(merged.ffn_chunk, Some(ffn_chunk));
        assert_eq!(merged.cfg_batching, Some(CfgBatching::Sequential));
        assert_eq!(merged.prefix_kv_cache, Some(PrefixKvCacheMode::Cached));

        {
            let mut observer = handle.execution().observer();
            let id = RenderPhaseIdentity {
                pass: 0,
                phase: 0,
                geometry: fixture.context.geometry,
            };
            observer.on_enter_phase(MemoryPhase::Denoise, &id).unwrap();
            observer
                .on_materialize_transformer_window(0, TRANSFORMER_WINDOW_SIZE)
                .unwrap();
            observer.on_leave_phase(MemoryPhase::Denoise).unwrap();
        }
        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(handle.finish(MemoryRunOutcome::Complete).is_err());

        let registry = crate::provider_registry().unwrap();
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }
}
