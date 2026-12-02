//! Candle/CUDA Qwen-Image adoption of the shared image memory ladder (sc-15817).
//!
//! The base and edit routes share one provider contract. Rung 1 uses the existing request-scoped
//! conditioning/render residency split; rung 2 drives the head-once/tail-tiled Qwen VAE; rung 3
//! supplies the shared attention planner; and rung 4 materializes the uniform 60-block DiT trunk
//! through the shared Candle block-window driver. Catalog calibration remains entry-specific.

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, AdapterResidencyMode, GenerationMemory, GenerationRequest, LoadShape, LoadSpec,
    MemoryAssetFacts, MemoryComponentKind, MemoryComponentResidency, MemoryFormulaVariable,
    MemoryGeometry, MemoryMode, MemoryNumericTier, MemoryPhase, MemoryPrerequisiteScope,
    MemoryProfileGates, MemoryProfileTier, MemoryProviderContract, MemoryRequestScope,
    MemoryResidentComponent, MemoryRunContext, MemoryRunOutcome, MemorySafetyDecision,
    MemoryStrategy, PerComponentBytes, Precision, ProviderMemoryProfile, Quant,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RoutePrerequisiteEdge, RoutePrerequisiteEmission, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{MemoryCalibrationIdentity, MemoryStrategySupport};

pub(crate) const DECODE_TILE_EDGE: u32 = 512;
pub(crate) const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 448, 384, 320, 256];
pub(crate) const DECODE_OVERLAP: u32 = 64;
#[cfg(test)]
pub(crate) const REJECTED_SUB_512_OVERLAP: u32 = 96;
pub(crate) const ATTENTION_CHUNK_SIZE: u32 =
    gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
pub(crate) const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 15, 30];
#[cfg(test)]
pub(crate) const DEFAULT_TRANSFORMER_WINDOW: usize = 1;
pub(crate) const TRANSFORMER_BLOCKS: u32 = 60;
pub const CALIBRATION_FINGERPRINT: &str =
    "qwen-image-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v2";

fn streamable(spec: &LoadSpec) -> bool {
    // File and Dir share the provider identity, but the evidence matrix has no source axis. Keep the
    // imported path's rung 4 Missing until its pinned/re-openable implementation is measured directly;
    // a snapshot measurement must not be claimed for a File source.
    matches!(spec.load_shape, LoadShape::DeferredMaterialization)
        && matches!(spec.weights, WeightsSource::Dir(_))
        && spec.adapters.is_empty()
        && spec.pid.is_none()
}

fn cast_component_bytes(
    path: &std::path::Path,
    float_width: u64,
    component: &str,
    validate_name: impl Fn(&str) -> gen_core::Result<()>,
) -> gen_core::Result<u64> {
    let tensors = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
    cast_tensor_headers_bytes(&tensors, float_width, component, validate_name)
}

fn cast_tensor_headers_bytes(
    tensors: &[gen_core::weightsmeta::SafetensorsTensorHeader],
    float_width: u64,
    component: &str,
    validate_name: impl Fn(&str) -> gen_core::Result<()>,
) -> gen_core::Result<u64> {
    use gen_core::weightsmeta::Dtype;

    if tensors.is_empty() {
        return Err(gen_core::Error::Msg(format!(
            "qwen-image imported {component} contains no tensors"
        )));
    }
    tensors.iter().try_fold(0_u64, |total, tensor| {
        validate_name(&tensor.name)?;
        let resident = match tensor.dtype {
            Dtype::U8 | Dtype::U32 | Dtype::I16 | Dtype::I32 | Dtype::I64 => tensor.data_bytes,
            Dtype::U16 => tensor.materialized_bytes(4)?,
            Dtype::F8_E4M3
            | Dtype::F16
            | Dtype::BF16
            | Dtype::F32
            | Dtype::F64 => tensor.materialized_bytes(float_width)?,
            dtype => {
                return Err(gen_core::Error::Unsupported(format!(
                    "qwen-image imported {component} tensor {:?} uses unsupported Candle dtype {dtype:?}",
                    tensor.name
                )))
            }
        };
        total.checked_add(resident).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "qwen-image imported {component} resident byte sum overflow"
            ))
        })
    })
}

fn imported_dit_bytes(path: &std::path::Path) -> gen_core::Result<u64> {
    const PREFIX: &str = "model.diffusion_model.";
    cast_component_bytes(path, 2, "DiT", |name| {
        let Some(mapped) = name.strip_prefix(PREFIX) else {
            return Err(gen_core::Error::Msg(format!(
                "qwen-image ComfyUI DiT tensor {name:?} is outside the required {PREFIX:?} namespace"
            )));
        };
        if mapped.is_empty() {
            return Err(gen_core::Error::Msg(
                "qwen-image ComfyUI DiT tensor maps to an empty key".into(),
            ));
        }
        Ok(())
    })
}

/// On-disk key prefixes of the Qwen-Image VAE's **decode half** — everything the decode-only
/// `QwenVae::new` reads: `post_quant_conv` + `decoder.*` in diffusers naming (the snapshot `vae/`),
/// `conv2.*` + `decoder.*` in the native WAN naming a ComfyUI single file ships before
/// `comfyui::remap_vae_wan_to_diffusers` renames it.
const VAE_DECODER_PREFIXES: &[&str] = &["decoder.", "post_quant_conv.", "conv2."];

/// The encoder half — `quant_conv` + `encoder.*` (diffusers) / `conv1.*` + `encoder.*` (WAN) —
/// which only `QwenVaeEncoder::new` reads.
const VAE_ENCODER_PREFIXES: &[&str] = &["encoder.", "quant_conv.", "conv1."];

/// Whether `provider_id`'s loaders build `QwenVaeEncoder` beside the decoder: the edit route
/// (`edit.rs`, both the warm and the staged legs, for the reference encode) and the Fun-Control
/// route (`control_fun.rs`, for the control-image encode). `qwen_image` builds nothing but
/// `QwenVae` (`load_vae_seq` / the resident load).
fn builds_vae_encoder(provider_id: &str) -> bool {
    matches!(
        provider_id,
        "qwen_image_edit" | "qwen_image_2512_fun_control"
    )
}

/// f32 resident bytes of the VAE tensors `provider_id`'s loaders actually materialize: the decode
/// half on every route, plus the encoder half where [`builds_vae_encoder`]. Both loaders read
/// through an mmap-backed `VarBuilder` (or, for the ComfyUI file, a host map the device copy is
/// drawn from key by key), so a tensor neither constructor names never reaches the device —
/// charging the whole file billed the t2i route for an encoder it never builds (epic SC-22657,
/// E1). A source with no decoder tensors is refused rather than priced at zero: `QwenVae::new`
/// fails on it too.
fn vae_component_bytes(
    path: &std::path::Path,
    provider_id: &str,
    component: &str,
) -> gen_core::Result<u64> {
    let with_encoder = builds_vae_encoder(provider_id);
    let starts_with_any =
        |name: &str, prefixes: &[&str]| prefixes.iter().any(|prefix| name.starts_with(prefix));
    let loaded = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?
        .into_iter()
        .filter(|tensor| {
            starts_with_any(&tensor.name, VAE_DECODER_PREFIXES)
                || (with_encoder && starts_with_any(&tensor.name, VAE_ENCODER_PREFIXES))
        })
        .collect::<Vec<_>>();
    if !loaded
        .iter()
        .any(|tensor| starts_with_any(&tensor.name, VAE_DECODER_PREFIXES))
    {
        return Err(gen_core::Error::Unsupported(format!(
            "qwen-image {component} {} has no `decoder.` / `post_quant_conv` tensors for `QwenVae` to load",
            path.display()
        )));
    }
    cast_tensor_headers_bytes(&loaded, 4, component, |_| Ok(()))
}

fn selected_language_encoder_bytes(
    spec: &LoadSpec,
    base: &std::path::Path,
) -> gen_core::Result<u64> {
    let selected = crate::ENCODER_CONTRACT.source_for_load(spec, base)?;
    let tensors = selected.materialized_language_tensor_headers(&crate::ENCODER_CONTRACT)?;
    cast_tensor_headers_bytes(&tensors, 4, "selected text encoder", |_| Ok(()))
}

fn base_vision_encoder_bytes(base: &std::path::Path) -> gen_core::Result<u64> {
    let source = crate::ENCODER_CONTRACT
        .validate_source_against_base(&WeightsSource::Dir(base.join("text_encoder")), base)?;
    let tensors = source.materialized_vision_tensor_headers(
        &crate::VISION_ENCODER_CONTRACT,
        &crate::ENCODER_CONTRACT,
    )?;
    cast_tensor_headers_bytes(&tensors, 4, "base vision encoder", |_| Ok(()))
}

fn conditioning_encoder_bytes(
    provider_id: &str,
    spec: &LoadSpec,
    base: &std::path::Path,
) -> gen_core::Result<u64> {
    let language = selected_language_encoder_bytes(spec, base)?;
    if provider_id != "qwen_image_edit" {
        return Ok(language);
    }
    language
        .checked_add(base_vision_encoder_bytes(base)?)
        .ok_or_else(|| gen_core::Error::Msg("qwen-image conditioning byte sum overflow".into()))
}

const QWEN_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const QWEN_ATTENTION_CHUNKS: &[u32] = &[ATTENTION_CHUNK_SIZE];
const QWEN_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const QWEN_PREREQUISITES: &[RoutePrerequisiteEdge] = &[
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedDecode,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedAttention,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
    RoutePrerequisiteEdge {
        strategy: MemoryStrategy::BoundedTransformerResidency,
        prerequisite: MemoryStrategy::StagedResidency,
        scope: MemoryPrerequisiteScope::EngagedInSameRequest,
        emission: RoutePrerequisiteEmission::Always,
    },
];
const QWEN_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];

pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CANDLE_STAGED,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: QWEN_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: QWEN_ATTENTION_CHUNKS,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: QWEN_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: QWEN_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: QWEN_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::Fixed(CALIBRATION_FINGERPRINT),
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
        lifecycle_phases_override: None,
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    architecture_facts(spec)
}

pub(crate) fn validate_load(provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    if provider_id == crate::MODEL_ID {
        crate::validate_load_spec(spec)?;
    }
    if provider_id == "qwen_image_edit" {
        crate::edit::validate_memory_load_spec(spec)
            .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
        crate::edit::validate_memory_artifact_recipe(spec)
            .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
        let loaded_quant = snapshot_quant_tier(spec, provider_id)?;
        if loaded_quant != spec.quantize {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: canonical tier {:?} resolves to {loaded_quant:?}",
                spec.quantize
            )));
        }
    }
    Ok(())
}

pub(crate) fn runtime_facts(
    provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let streamable = streamable(spec);
    let base = gen_core::require_base_snapshot(spec, provider_id)?;
    let components = match &spec.weights {
        WeightsSource::Dir(root) => {
            let mut components = PerComponentBytes::from_spec_subdirs(
                spec,
                &["text_encoder"],
                &["transformer"],
                &["vae"],
            )
            .unwrap_or_default();
            components.text_encoder = conditioning_encoder_bytes(provider_id, spec, base)?;
            // The VAE is materialized at `lib.rs`'s `ENC_DTYPE` (f32) on EVERY route —
            // `load_vae_seq` builds `QwenVae` from `component_vb("vae", ENC_DTYPE)` for a snapshot
            // exactly as the ComfyUI arm below does for an imported file — so the snapshot's bf16
            // on-disk sum under-priced the resident decoder by 2x while the imported route beside
            // it was already f32-priced (epic SC-22657, E1). Only the tensors this route's
            // constructors read are priced (`vae_component_bytes`): the decode half, plus the
            // encoder half on the edit route that builds `QwenVaeEncoder`. The DiT stays an on-disk
            // sum: it is materialized at `DIT_DTYPE` (bf16), the width the hosted tiers ship.
            let vae_dir = root.join("vae");
            components.vae = if gen_core::weightsmeta::safetensors_path_bytes(&vae_dir) == 0 {
                // A partial tree with no `vae/` component contributed `0` through the directory
                // sum this replaced; keep that, and let the loader be the seam that fails on it.
                0
            } else {
                vae_component_bytes(&vae_dir, provider_id, "snapshot VAE")?
            };
            components
        }
        WeightsSource::File(path) => {
            let vae = match spec.components.get(gen_core::COMFYUI_VAE_COMPONENT) {
                Some(WeightsSource::Dir(path)) => vae_component_bytes(path, provider_id, "VAE")?,
                Some(WeightsSource::File(path)) => spec
                    .read_file_unchanged_if_prepared(path, |p| {
                        vae_component_bytes(p, provider_id, "VAE")
                    })?,
                None => vae_component_bytes(&base.join("vae"), provider_id, "base VAE")?,
            };
            PerComponentBytes {
                text_encoder: conditioning_encoder_bytes(provider_id, spec, base)?,
                dit: spec.read_file_unchanged_if_prepared(path, imported_dit_bytes)?,
                vae,
            }
        }
    };
    let overlay_bytes = if provider_id == "qwen_image_edit" {
        adapter_overlay_bytes(spec, base)?
    } else {
        0
    };
    let resident_components = if overlay_bytes > 0 {
        vec![MemoryResidentComponent {
            id: "qwen_edit_adapter_stack".to_owned(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: overlay_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        }]
    } else {
        Vec::new()
    };
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes: components
                .text_encoder
                .saturating_add(components.dit)
                .saturating_add(components.vae),
            conditioning_bytes: components.text_encoder,
            transformer_bytes: components.dit,
            decoder_bytes: components.vae,
            overlay_bytes,
        },
        resident_components,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: None,
        streamable_override: Some(streamable),
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

pub(crate) fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    if let Ok(route) = crate::route_for_id(provider_id) {
        return route.memory_contract_for_route(spec);
    }
    if provider_id == "qwen_image_2512_fun_control" {
        let mut route = crate::route_control();
        route.route_id = "qwen_image_2512_fun_control";
        route.structure.memory_contract = Some(memory_contract_spec());
        route.bindings = route
            .bindings
            .with_snapshot_architecture(snapshot_architecture_facts)
            .with_memory_load_validation(validate_load);
        return route.derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime_facts("qwen_image_2512_fun_control", spec)?,
        );
    }
    Err(gen_core::Error::Unsupported(format!(
        "unknown Qwen-Image memory provider {provider_id}"
    )))
}

fn adapter_overlay_bytes(spec: &LoadSpec, base: &std::path::Path) -> gen_core::Result<u64> {
    if spec.adapters.is_empty() {
        return Ok(0);
    }
    let additive = crate::adapters::adapters_additive_capable(&spec.adapters)
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
    let packed = crate::transformer_is_packed(&base.join("transformer"));
    if packed && !additive {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_edit: packed tiers require an additive-capable adapter stack".to_owned(),
        ));
    }
    let mode = if additive {
        AdapterResidencyMode::Additive
    } else {
        AdapterResidencyMode::Folded
    };
    // sc-24163: the additive install (`crate::adapters`) upcasts every LoRA factor to f32 and the
    // bf16 DiT's forward caches a bf16 copy beside it (`AdaptLinear::push_lora`). A LoKr goes through
    // `LokrFactors::build` + `push_lokr_structured`, which materializes a low-rank `w2_a·w2_b` to its
    // full `[b, d]` in f32 and caches `w1`/`w2ᵀ` at bf16, so each LoKr module is priced from its
    // Kronecker dims. Neither is the file length.
    gen_core::adapter_stack_upcast_resident_bytes(
        &spec.adapters,
        mode,
        crate::edit::DIT_DTYPE.size_in_bytes() as u64,
        gen_core::UpcastLoraCopy::Cached,
    )
    .ok_or_else(|| {
        gen_core::Error::Unsupported(
            "qwen_image_edit: every additive adapter must have a non-zero safetensors residency"
                .to_owned(),
        )
    })
}

/// Activation dtype the loaded Qwen-Image denoise trunk computes in. `lib.rs` pins
/// `DIT_DTYPE = DType::BF16` for the 20B transformer — the bottleneck this contract's phase
/// envelope prices — so this is the provider's real activation width, not a memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Architecture axes for the Qwen-Image base and edit routes (epic SC-22657, E2).
///
/// The loader never parses `transformer/config.json`: `QwenTransformer` is constructed from the
/// hardcoded [`crate::config::TransformerConfig::qwen_image`] (the 2512 refresh is a verbatim
/// drop-in of it), and the latent/patch axes are the `crate::config` constants the packing path
/// executes against. Reading those same declarations keeps the published geometry identical to the
/// model actually built.
///
/// `vae_temporal_scale` stays `None`. Qwen-Image decodes through `AutoencoderKLQwenImage`, a
/// causal-Conv3d **video** autoencoder — but this crate runs it collapsed to a single frame
/// (`src/vae.rs`: each `[O, I, kD, kH, kW]` weight reduces to its last depth tap and a plain
/// `causal_conv2d`, and the upsamplers' `time_conv` is skipped entirely). On that image path no
/// frames-per-latent axis exists to declare, so the axis is absent rather than zero (E2).
fn architecture_facts(spec: &LoadSpec) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    // Weights-free contract surfaces name a sentinel path that is deliberately not on disk: no
    // pipeline has been resolved there, so no axis is knowable and every one stays `None`.
    //
    // A ComfyUI single-file import IS a resolved pipeline, so it declares the same axes as a
    // snapshot. `architecture_facts::snapshot_root` answers `None` for every `WeightsSource::File`,
    // which left the loaded imported route publishing `MemoryArchitectureFacts::default()` — no
    // axis at all under a lifecycle-phase formula, which the E2 conformance gate rejects and which
    // no caller could estimate an activation from. None of these axes come from the snapshot
    // anyway: the loader builds `QwenTransformer` from the hardcoded
    // `config::TransformerConfig::qwen_image()` and packs against the `config` constants on both
    // source shapes (epic SC-22657, E2).
    let resolved = match &spec.weights {
        WeightsSource::Dir(root) => root.is_dir(),
        WeightsSource::File(path) => path.is_file(),
    };
    if !resolved {
        return gen_core::MemoryArchitectureFacts::default();
    }
    let dit = crate::config::TransformerConfig::qwen_image();
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(dit.num_heads),
        head_dim: af::declared(dit.head_dim),
        transformer_blocks: af::declared(dit.num_layers),
        // `config::PATCH` — the DiT's 2x2 packing (`in_channels = LATENT_CHANNELS * PATCH²`).
        patch_size: af::declared(crate::config::PATCH),
        latent_channels: af::declared(crate::config::LATENT_CHANNELS),
        // The decoder tail's own x8 (`vae::TAIL_TILING.spatial_scale`, the geometry the tiled
        // decode executes against), not a literal restating it. `config::SIZE_MULTIPLE` is that
        // scale times `config::PATCH`, which the tests pin.
        vae_spatial_scale: u32::try_from(crate::vae::TAIL_TILING.spatial_scale)
            .ok()
            .filter(|scale| *scale != 0),
        // Structurally absent on the image path — see the doc comment above.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
    }
}

pub(crate) fn snapshot_quant_tier(
    spec: &LoadSpec,
    provider_id: &str,
) -> gen_core::Result<Option<Quant>> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root,
        WeightsSource::File(_) => return Ok(None),
    };
    let config = root.join("transformer/config.json");
    let packed = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(&config),
"crates/media/candle-gen/candle-gen-qwen-image/src/memory_strategy.rs::snapshot_quant_tier::std::fs::read_to_string@24129",
ArtifactInput,
&config,
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| candle_gen::quant::PackedConfig::from_config(&value));
    candle_gen::quant::packed_quant_tier(packed, provider_id, "transformer")
}

pub(crate) fn resolved_numeric_tier(
    spec: &LoadSpec,
    provider_id: &str,
) -> gen_core::Result<MemoryNumericTier> {
    Ok(MemoryNumericTier {
        precision: Precision::Bf16,
        quant: snapshot_quant_tier(spec, provider_id)?,
        component_precision_floors: &[],
    })
}

/// Resolve the exact executable contract identity and loaded numeric tier used by V1 evidence.
#[cfg(test)]
pub(crate) fn evidence_identity_and_tier(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<(MemoryCalibrationIdentity, MemoryNumericTier)> {
    let contract = provider_contract(provider_id, spec)?;
    let calibration = contract.calibration.ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{provider_id}: executable memory contract has no calibration identity"
        ))
    })?;
    Ok((calibration, resolved_numeric_tier(spec, provider_id)?))
}

/// The Candle Qwen-Image memory profile (sc-27307): the snapshot's packed transformer width names
/// the tier and the native-VAE refusals run after the shared pipeline admits. The bespoke edit
/// route layers its own load-spec-bound gate ([`validate_edit_route`], the artifact recipe) on top.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: MemoryProfileTier::Resolved(profile_tier),
    rejection: gen_core::MemoryRejectionRendering::ValidationError,
    gates: MemoryProfileGates::after(native_vae_route_gate),
    ..ProviderMemoryProfile::STANDARD
};

fn profile_tier(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    let provider_id = contract.provider_id.as_str();
    resolved_numeric_tier(spec, provider_id)
}

fn bf16_tier(loaded_quant: Option<Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: loaded_quant,
        component_precision_floors: &[],
    }
}

fn native_vae_route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let provider_id = &contract.provider_id;
    if context.has_phases {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: optimized memory strategies do not cover multi-phase denoise"
        )));
    }
    if context.use_pid && context.selection.strategy.is_optimized() {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: PiD uses an alternate decode planner and cannot consume this native-VAE memory selection"
        )));
    }
    Ok(())
}

pub(crate) fn validate_context(
    _provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
) -> gen_core::Result<()> {
    gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, bf16_tier(loaded_quant))
}

/// Validate the request axes owned by the bespoke Qwen-Image-Edit route. The shared safety check
/// binds the calibration handshake, load shape, tier, selection, and budget; this gate binds the
/// remaining provider semantics that must not cross between base/edit, plain/adapter, or unrelated
/// request envelopes.
fn validate_edit_route(context: &MemoryRunContext, has_adapters: bool) -> gen_core::Result<()> {
    let supported_mode = context.mode == MemoryMode::Edit
        || matches!(&context.mode, MemoryMode::Other(mode) if mode == "character_image");
    if !supported_mode {
        return Err(gen_core::Error::Unsupported(format!(
            "qwen_image_edit: memory mode {:?} is neither edit nor character_image",
            context.mode
        )));
    }
    if context.geometry.batch != 1
        || context.geometry.frames != 1
        || !(1..=5).contains(&context.geometry.reference_count)
        || !context.has_reference
    {
        return Err(gen_core::Error::Unsupported(format!(
            "qwen_image_edit: memory context requires batch=1, frames=1, and 1..=5 references (got batch={}, frames={}, references={}, has_reference={})",
            context.geometry.batch,
            context.geometry.frames,
            context.geometry.reference_count,
            context.has_reference
        )));
    }
    if context.geometry.width == 0 || context.geometry.height == 0 {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_edit: memory context requires non-zero image geometry".to_owned(),
        ));
    }
    if context.use_pid {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_edit: PiD is not implemented by the bespoke edit provider".to_owned(),
        ));
    }
    if context.has_phases {
        return Err(gen_core::Error::Unsupported(
            "qwen_image_edit: multi-phase denoise is not implemented by the bespoke edit provider"
                .to_owned(),
        ));
    }
    let expected_overlay = has_adapters.then_some("lora");
    if context.overlay.as_deref() != expected_overlay {
        return Err(gen_core::Error::Unsupported(format!(
            "qwen_image_edit: memory overlay {:?} does not match loaded adapter profile {:?}",
            context.overlay, expected_overlay
        )));
    }
    Ok(())
}

pub(crate) fn validate_edit_context(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
    has_adapters: bool,
) -> gen_core::Result<()> {
    validate_context("qwen_image_edit", contract, context, loaded_quant)?;
    validate_edit_route(context, has_adapters)
}

pub(crate) fn admission_safety_check(
    provider_id: &str,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
) -> MemorySafetyDecision {
    let validated = if provider_id == "qwen_image_edit" {
        validate_edit_context(contract, context, loaded_quant, false)
    } else {
        validate_context(provider_id, contract, context, loaded_quant)
    };
    MemorySafetyDecision::from_validation(validated)
}

pub(crate) struct QwenMemoryScope {
    provider_id: &'static str,
    device: Device,
    geometry: MemoryGeometry,
    memory: Option<GenerationMemory>,
    transformer_window: Option<u32>,
    use_pid: bool,
    finished: bool,
}

impl QwenMemoryScope {
    pub(crate) fn new(
        provider_id: &'static str,
        device: Device,
        contract: &MemoryProviderContract,
        context: &MemoryRunContext,
    ) -> Self {
        Self {
            provider_id,
            device,
            geometry: context.geometry,
            memory: contract.generation_memory(&context.selection),
            transformer_window: contract
                .engages(
                    context.selection.strategy,
                    MemoryStrategy::BoundedTransformerResidency,
                )
                .then_some(context.selection.parameters.transformer_window_size)
                .flatten(),
            use_pid: context.use_pid,
            finished: false,
        }
    }

    fn ensure_active(&self) -> gen_core::Result<()> {
        if self.finished {
            Err(gen_core::Error::Msg(format!(
                "{}: memory-strategy request scope is already finished",
                self.provider_id
            )))
        } else {
            Ok(())
        }
    }

    fn validate_geometry(&self, geometry: MemoryGeometry) -> gen_core::Result<()> {
        if geometry.width == self.geometry.width
            && geometry.height == self.geometry.height
            && geometry.frames == self.geometry.frames
            && geometry.reference_count == self.geometry.reference_count
            && geometry.batch > 0
            && geometry.batch <= self.geometry.batch
        {
            return Ok(());
        }
        Err(gen_core::Error::Unsupported(format!(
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
}

impl MemoryRequestScope for QwenMemoryScope {
    fn configure_request(&mut self, request: &mut GenerationRequest) -> gen_core::Result<()> {
        self.ensure_active()?;
        if request.use_pid() != self.use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request PiD route changed after memory admission",
                self.provider_id
            )));
        }
        if request.width != self.geometry.width
            || request.height != self.geometry.height
            || request.count != self.geometry.batch
            || request.memory_reference_count() != self.geometry.reference_count
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request geometry {}x{} count {} references={} does not match admitted {}x{} count {} references={}",
                self.provider_id,
                request.width,
                request.height,
                request.count,
                request.memory_reference_count(),
                self.geometry.width,
                self.geometry.height,
                self.geometry.batch,
                self.geometry.reference_count
            )));
        }
        request.memory = self.memory;
        Ok(())
    }

    fn enter_phase(&mut self, _phase: MemoryPhase) -> gen_core::Result<()> {
        self.ensure_active()
    }

    fn leave_phase(&mut self, _phase: MemoryPhase) -> gen_core::Result<()> {
        self.ensure_active()
    }

    fn configure_decode(
        &mut self,
        tile_edge: u32,
        overlap: u32,
        geometry: MemoryGeometry,
    ) -> gen_core::Result<()> {
        self.ensure_active()?;
        self.validate_geometry(geometry)?;
        if self.use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: PiD uses an alternate decoder whose explicit tile plan is not wired",
                self.provider_id
            )));
        }
        candle_gen::request_scope::validate_r2_decode_domain(
            self.provider_id,
            &gen_core::QWEN_IMAGE_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            Some(tile_edge),
            Some(overlap),
        )
    }

    fn configure_attention(&mut self, chunk_size: u32) -> gen_core::Result<()> {
        self.ensure_active()?;
        if chunk_size == ATTENTION_CHUNK_SIZE {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: attention chunk size is fixed at {ATTENTION_CHUNK_SIZE}, got {chunk_size}",
                self.provider_id
            )))
        }
    }

    fn materialize_transformer_window(
        &mut self,
        first_block: u32,
        block_count: u32,
    ) -> gen_core::Result<()> {
        self.ensure_active()?;
        let Some(window) = self.transformer_window else {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: bounded transformer residency was not selected",
                self.provider_id
            )));
        };
        if window == 0 || block_count == 0 || !first_block.is_multiple_of(window) {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: transformer window {window} requires a non-zero block count and aligned start, got {block_count} blocks at {first_block}",
                self.provider_id
            )));
        }
        if first_block >= TRANSFORMER_BLOCKS {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: transformer window starts past the {TRANSFORMER_BLOCKS}-block stack",
                self.provider_id
            )));
        }
        let expected = window.min(TRANSFORMER_BLOCKS - first_block);
        if block_count == expected {
            Ok(())
        } else {
            Err(gen_core::Error::Unsupported(format!(
                "{}: admitted window {window} requires {expected} blocks at {first_block}, got {block_count}",
                self.provider_id
            )))
        }
    }

    fn finish(&mut self, _outcome: MemoryRunOutcome) -> gen_core::Result<()> {
        self.ensure_active()?;
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
        )
        .map_err(gen_core::Error::from)?;
        self.finished = true;
        Ok(())
    }
}

impl Drop for QwenMemoryScope {
    fn drop(&mut self) {
        if !self.finished {
            let _ = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
                &candle_gen::exec_policy::CandleExecPolicy::new(self.device.clone()),
            );
            self.finished = true;
        }
    }
}

/// The weights-free twin of [`admission_safety_check`]. The bespoke edit route first binds its
/// artifact recipe and adapter overlay, which only the load spec names.
pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if contract.provider_id == "qwen_image_edit" {
        let recipe = match crate::edit::validate_memory_artifact_recipe(spec) {
            Ok(recipe) => recipe,
            Err(error) => {
                return MemorySafetyDecision::rejected(error);
            }
        };
        if let Err(error) = crate::edit::validate_memory_recipe_context(recipe, context) {
            return MemorySafetyDecision::rejected(error);
        }
    }
    match MEMORY_PROFILE.tier.resolve(spec, contract) {
        Ok(tier) => {
            let result = if contract.provider_id == "qwen_image_edit" {
                validate_edit_context(contract, context, tier.quant, !spec.adapters.is_empty())
            } else {
                gen_core::standard_validate_context(&MEMORY_PROFILE, contract, context, tier)
            };
            MemorySafetyDecision::from_validation(result)
        }
        Err(error) => MemorySafetyDecision::rejected(error),
    }
}

pub(crate) fn registered_valid_fixture(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    if contract.provider_id != "qwen_image_edit" {
        return gen_core::standard_registered_valid_fixture(
            &MEMORY_PROFILE,
            spec,
            contract,
            strategy,
        );
    }
    // The edit route's fixture carries an exact base-artifact receipt for its recipe gate.
    if !strategy.is_optimized() {
        return Ok(Vec::new());
    }
    let context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        resolved_numeric_tier(spec, &contract.provider_id)?,
        gen_core::MemoryBehaviorRoute {
            mode: MemoryMode::Edit,
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: (!spec.adapters.is_empty()).then(|| "lora".to_owned()),
        },
    )?;
    let exact_base = std::path::PathBuf::from("models--SceneWorks--qwen-image-edit-2511-mlx")
        .join("snapshots")
        .join("0dfbf3a018bcee42d77de14494c35f97a7531def")
        .join("bf16");
    let mut exact_spec = spec.clone();
    exact_spec.weights = WeightsSource::Dir(exact_base);
    exact_spec.resolved_route = Some(crate::edit::EDIT_2511_BASE_ROUTE.to_owned());
    Ok(vec![
        gen_core::MemoryBehaviorFixture::new(context).with_load_spec(exact_spec)
    ])
}

pub(crate) fn registered_begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    if provider_id != "qwen_image_edit" {
        return gen_core::standard_begin_request(
            &MEMORY_PROFILE,
            provider_id,
            spec,
            contract,
            context,
            registered_scope,
        );
    }
    let recipe = crate::edit::validate_memory_artifact_recipe(spec)
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
    crate::edit::validate_memory_recipe_context(recipe, context)
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
    let quant = snapshot_quant_tier(spec, provider_id)?;
    validate_edit_context(contract, context, quant, !spec.adapters.is_empty())?;
    registered_scope(provider_id, spec, contract, context, bf16_tier(quant))
}

fn registered_scope(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    Ok(Some(Box::new(QwenMemoryScope::new(
        provider_id,
        Device::Cpu,
        contract,
        context,
    ))))
}

#[cfg(test)]
mod tests {
    use super::*;
    use gen_core::{MemorySelection, MemoryStrategyParameters};

    #[test]
    fn catalog_contract_fixtures_are_weights_free_but_production_admission_stays_strict() {
        let spec = LoadSpec::new(WeightsSource::Dir(
            "Z:\\nonexistent\\qwen-image-catalog-fixture".into(),
        ));
        for provider_id in [crate::MODEL_ID, "qwen_image_edit"] {
            let contract = crate::route_for_id(provider_id)
                .unwrap()
                .weights_free_memory_contract(&spec)
                .expect("catalog fixture must not traverse the synthetic source");
            assert_eq!(contract.provider_id, provider_id);
            assert_eq!(contract.asset_facts, MemoryAssetFacts::default());
            assert!(
                provider_contract(provider_id, &spec).is_err(),
                "production admission must still validate {provider_id} assets"
            );
        }
    }

    /// AC (epic SC-22657, E2): both Qwen-Image routes publish the geometry the loader actually
    /// builds — the `TransformerConfig::qwen_image` trunk plus the `crate::config` latent/patch
    /// constants — the contract passes the shared facts conformance check, and the weights-free
    /// surface (whose sentinel root is not on disk) publishes nothing at all.
    ///
    /// The contract is driven through the shared builder rather than [`provider_contract`]: the
    /// production entry point admits exact encoder and component byte inventories, which a
    /// synthetic snapshot cannot supply, and both entry points reach the identical facts.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        let mut snapshot = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        snapshot.load_shape = LoadShape::DeferredMaterialization;
        for provider_id in [crate::MODEL_ID, "qwen_image_edit"] {
            let route = crate::route_for_id(provider_id).unwrap();
            let contract = route
                .derive_memory_contract_with_overrides(
                    &snapshot,
                    RouteMemoryDerivationMode::Production,
                    Default::default(),
                )
                .unwrap();
            assert_eq!(
                contract.architecture_facts,
                gen_core::MemoryArchitectureFacts {
                    // `TransformerConfig::qwen_image()`: num_heads / head_dim / num_layers.
                    attention_heads: Some(24),
                    head_dim: Some(128),
                    transformer_blocks: Some(60),
                    // `config::PATCH`.
                    patch_size: Some(2),
                    // `config::LATENT_CHANNELS`.
                    latent_channels: Some(16),
                    // `config::SIZE_MULTIPLE 16` = x8 VAE downscale then the 2x2 DiT patch.
                    vae_spatial_scale: Some(8),
                    // Structurally absent: `AutoencoderKLQwenImage` is a 3-D autoencoder run
                    // collapsed to a single frame here, so the image path has no temporal axis.
                    vae_temporal_scale: None,
                    // `lib.rs: DIT_DTYPE = DType::BF16`.
                    activation_dtype_width: Some(2),
                },
                "{provider_id} architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
            // SC-22667: the scale is the decoder tail's own tiling geometry, and together with the
            // DiT patch it IS the enforced size multiple. Mutation that fails this: a bare literal
            // that drifts from `vae::TAIL_TILING.spatial_scale` (the shape under review).
            assert_eq!(
                contract.architecture_facts.vae_spatial_scale,
                Some(crate::vae::TAIL_TILING.spatial_scale as u32)
            );
            assert_eq!(
                contract.architecture_facts.vae_spatial_scale.unwrap()
                    * contract.architecture_facts.patch_size.unwrap(),
                crate::config::SIZE_MULTIPLE
            );

            // The registry's weights-free surface resolves nothing on disk, so no axis is knowable.
            let weights_free = LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ));
            let contract = route.weights_free_memory_contract(&weights_free).unwrap();
            assert!(
                contract.architecture_facts.is_empty(),
                "{provider_id} weights-free facts must be empty"
            );
            // A weights-free contract legitimately declares nothing, so the E2 config-derived gate
            // does not apply to it; the byte-decomposition half of the conformance walk still does.
            gen_core_testkit::assert_memory_contract_asset_facts_conform(&contract);
        }
    }

    fn write_control(path: &std::path::Path) {
        let mut header =
            br#"{"control.weight":{"dtype":"BF16","shape":[2,64],"data_offsets":[0,256]}}"#
                .to_vec();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend([0_u8; 256]);
        std::fs::write(path, bytes).unwrap();
    }

    fn write_typed_safetensors(path: &std::path::Path, tensors: &[(&str, &str, &[usize], usize)]) {
        let mut offset = 0_usize;
        let mut header = serde_json::Map::new();
        for (name, dtype, shape, bytes) in tensors {
            header.insert(
                (*name).to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes],
                }),
            );
            offset += bytes;
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.resize(bytes.len() + offset, 0);
        std::fs::write(path, bytes).unwrap();
    }

    fn file_spec(tmp: &tempfile::TempDir) -> LoadSpec {
        let root = tmp.path().join("base");
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        std::fs::create_dir_all(root.join("vae")).unwrap();
        write_typed_safetensors(
            &root.join("vae/model.safetensors"),
            &[("decoder.weight", "BF16", &[3], 6)],
        );
        let dit = tmp.path().join("dit.safetensors");
        write_typed_safetensors(
            &dit,
            &[("model.diffusion_model.img_in.weight", "F8_E4M3", &[2, 4], 8)],
        );
        LoadSpec::new(WeightsSource::File(dit))
            .with_component(gen_core::BASE_SNAPSHOT_COMPONENT, WeightsSource::Dir(root))
    }

    #[test]
    fn imported_file_asset_facts_follow_dit_bf16_and_te_vae_f32_load_dtypes() {
        let tmp = tempfile::tempdir().unwrap();
        let mut spec = file_spec(&tmp);
        let vae = tmp.path().join("imported-vae.safetensors");
        write_typed_safetensors(&vae, &[("decoder.weight", "F16", &[5], 10)]);
        spec.components.insert(
            gen_core::COMFYUI_VAE_COMPONENT.into(),
            WeightsSource::File(vae),
        );
        let contract = provider_contract("qwen_image", &spec).unwrap();
        let encoder = crate::ENCODER_CONTRACT;
        let attention = encoder.num_attention_heads * encoder.head_dim;
        let kv = encoder.num_key_value_heads * encoder.head_dim;
        let per_layer = attention * encoder.hidden_size
            + 2 * kv * encoder.hidden_size
            + encoder.hidden_size * attention
            + 2 * encoder.intermediate_size * encoder.hidden_size
            + encoder.hidden_size * encoder.intermediate_size
            + 2 * encoder.hidden_size
            + attention
            + 2 * kv;
        let conditioning_elements = encoder.vocab_size * encoder.hidden_size
            + encoder.num_hidden_layers * per_layer
            + encoder.hidden_size;
        let conditioning_bytes = (conditioning_elements as u64) * 4;
        assert_eq!(contract.asset_facts.conditioning_bytes, conditioning_bytes);
        assert_eq!(contract.asset_facts.transformer_bytes, 2 * 4 * 2);
        assert_eq!(contract.asset_facts.decoder_bytes, 5 * 4);
        assert_eq!(
            contract.asset_facts.base_bytes,
            conditioning_bytes + 2 * 4 * 2 + 5 * 4
        );
    }

    #[test]
    fn imported_file_contract_and_loader_share_the_full_typed_field_matrix() {
        let tmp = tempfile::tempdir().unwrap();
        let valid = file_spec(&tmp);
        let mut cases = vec![("valid", valid.clone())];

        let mut precision = valid.clone();
        precision.precision = Precision::Fp32;
        cases.push(("precision-is-accepted", precision));
        let mut pid = valid.clone();
        pid.pid = Some(gen_core::PidWeights {
            checkpoint: WeightsSource::File(tmp.path().join("pid.safetensors")),
            gemma: WeightsSource::Dir(tmp.path().join("gemma")),
        });
        cases.push(("pid-is-accepted", pid));

        let mut adapter = valid.clone();
        adapter.adapters.push(gen_core::AdapterSpec::new(
            tmp.path().join("adapter.safetensors"),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        cases.push(("adapter", adapter));
        let mut quant = valid.clone();
        quant.quantize = Some(Quant::Q4);
        cases.push(("quant", quant));
        let mut control = valid.clone();
        control.control = Some(WeightsSource::File(tmp.path().join("control.safetensors")));
        cases.push(("control", control));
        let mut extra = valid.clone();
        extra
            .extra_controls
            .push(WeightsSource::File(tmp.path().join("extra.safetensors")));
        cases.push(("extra-control", extra));
        let mut ip = valid.clone();
        ip.ip_adapter = Some(WeightsSource::File(tmp.path().join("ip.safetensors")));
        cases.push(("ip-adapter", ip));
        let mut identity = valid.clone();
        identity.identity = Some(gen_core::IdentityWeights::default());
        cases.push(("identity", identity));
        let mut external_te = valid.clone();
        let external_te_root = tmp.path().join("external-te");
        gen_core_testkit::write_encoder_contract_fixture(
            &external_te_root,
            crate::ENCODER_CONTRACT,
        )
        .unwrap();
        external_te.text_encoder = Some(WeightsSource::Dir(external_te_root));
        cases.push(("external-text-encoder", external_te));
        let mut unknown = valid.clone();
        unknown.components.insert(
            "unknown".into(),
            WeightsSource::File(tmp.path().join("unknown.safetensors")),
        );
        cases.push(("unknown-component", unknown));
        let mut vae_dir = valid.clone();
        vae_dir.components.insert(
            gen_core::COMFYUI_VAE_COMPONENT.into(),
            WeightsSource::Dir(tmp.path().join("vae-dir")),
        );
        cases.push(("vae-dir", vae_dir));

        for (name, spec) in cases {
            assert_eq!(
                crate::validate_load_spec(&spec).is_ok(),
                provider_contract("qwen_image", &spec).is_ok(),
                "File loader/contract validation drift for {name}"
            );
        }
    }

    fn spec(tmp: &tempfile::TempDir) -> LoadSpec {
        let root = tmp
            .path()
            .join("models--SceneWorks--qwen-image-edit-2511-mlx")
            .join("snapshots")
            .join("0dfbf3a018bcee42d77de14494c35f97a7531def")
            .join("bf16");
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        write_control(&root.join("transformer/model.safetensors"));
        // One BF16 [2, 64] decoder tensor beside one BF16 [2, 64] encoder tensor: only the edit
        // route, which builds `QwenVaeEncoder`, materializes the second.
        std::fs::create_dir_all(root.join("vae")).unwrap();
        write_typed_safetensors(
            &root.join("vae/model.safetensors"),
            &[
                ("decoder.conv_in.weight", "BF16", &[2, 64], 256),
                ("encoder.conv_in.weight", "BF16", &[2, 64], 256),
            ],
        );
        LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(gen_core::OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization)
            .with_resolved_route(crate::edit::EDIT_2511_BASE_ROUTE)
    }

    /// AC (epic SC-22657, E1): a snapshot's VAE is priced at the f32 width `load_vae_seq`
    /// materializes it at (`lib.rs`: `component_vb("vae", ENC_DTYPE)`), not at its bf16 on-disk
    /// encoding — the same basis the imported-file arm beside it already used — and over the
    /// tensors the route's constructors read: `QwenVae` is decode-only, so the t2i route is charged
    /// the decoder namespace alone, while edit and Fun-Control, which also build
    /// `QwenVaeEncoder`, are charged both halves.
    ///
    /// *Mutations that red this:* leaving `components.vae` as the raw
    /// `PerComponentBytes::from_spec_subdirs` directory sum (the shape under review); pricing the
    /// whole file at f32 on every route (`f32`-width `cast_component_bytes` without the namespace
    /// filter — the t2i figure doubles).
    #[test]
    fn a_snapshot_vae_is_priced_at_the_f32_width_its_loader_materializes() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let root = gen_core::require_base_snapshot(&spec, "qwen_image")
            .unwrap()
            .to_path_buf();
        let on_disk = gen_core::weightsmeta::safetensors_path_bytes(root.join("vae"));
        let contract = provider_contract("qwen_image_edit", &spec).unwrap();
        // The fixture's decoder AND encoder tensors, BF16 [2, 64] each, f32-materialized: the edit
        // route builds `QwenVaeEncoder` beside `QwenVae`.
        assert_eq!(contract.asset_facts.decoder_bytes, 2 * (2 * 64 * 4));
        assert_eq!(
            provider_contract("qwen_image_2512_fun_control", &spec)
                .unwrap()
                .asset_facts
                .decoder_bytes,
            2 * (2 * 64 * 4),
            "Fun-Control encodes its control image through `QwenVaeEncoder` too"
        );
        assert_eq!(
            provider_contract("qwen_image", &spec)
                .unwrap()
                .asset_facts
                .decoder_bytes,
            2 * 64 * 4,
            "the t2i route builds the decode-only `QwenVae`: the encoder tensor is not charged"
        );
        assert_ne!(
            contract.asset_facts.decoder_bytes, on_disk,
            "the resident f32 decoder is not the bf16 file the snapshot ships"
        );
        assert_eq!(
            contract.asset_facts.base_bytes,
            contract.asset_facts.conditioning_bytes
                + contract.asset_facts.transformer_bytes
                + contract.asset_facts.decoder_bytes
        );
    }

    /// AC (epic SC-22657, E2): the ComfyUI single-file route is a RESOLVED pipeline, so its loaded
    /// contract declares the same hardcoded geometry a snapshot load does. It previously published
    /// `MemoryArchitectureFacts::default()` — no axis at all under a lifecycle-phase formula —
    /// because `architecture_facts::snapshot_root` answers `None` for every `WeightsSource::File`.
    ///
    /// *Mutation that reds this:* restoring the `af::snapshot_root(spec).is_none()` gate, the shape
    /// under review.
    #[test]
    fn an_imported_single_file_route_declares_the_geometry_its_loader_builds() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = file_spec(&tmp);
        let contract = provider_contract("qwen_image", &spec).unwrap();
        assert!(
            contract.architecture_facts.has_declared_architecture_axis(),
            "a loaded imported route must declare the axes its trunk is built from"
        );
        assert_eq!(contract.architecture_facts.attention_heads, Some(24));
        assert_eq!(contract.architecture_facts.transformer_blocks, Some(60));
        assert_eq!(contract.architecture_facts.vae_temporal_scale, None);
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // An unresolved single file (no such path) still declares nothing.
        let unresolved = LoadSpec::new(WeightsSource::File(tmp.path().join("absent.safetensors")));
        assert!(architecture_facts(&unresolved).is_empty());
    }

    #[test]
    fn selected_encoder_pricing_ignores_nested_safetensors_that_the_loader_does_not_open() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let root = gen_core::require_base_snapshot(&spec, "qwen_image").unwrap();
        let baseline = selected_language_encoder_bytes(&spec, root).unwrap();

        let nested = root.join("text_encoder/nested");
        std::fs::create_dir_all(&nested).unwrap();
        write_control(&nested.join("not-a-direct-shard.safetensors"));

        assert_eq!(
            selected_language_encoder_bytes(&spec, root).unwrap(),
            baseline
        );
    }

    #[test]
    fn edit_prices_selected_language_plus_base_vision_while_t2i_and_control_exclude_visual() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let root = gen_core::require_base_snapshot(&spec, "qwen_image").unwrap();
        let language = selected_language_encoder_bytes(&spec, root).unwrap();
        let vision = base_vision_encoder_bytes(root).unwrap();

        let t2i = provider_contract("qwen_image", &spec).unwrap();
        let control = provider_contract("qwen_image_2512_fun_control", &spec).unwrap();
        let edit = provider_contract("qwen_image_edit", &spec).unwrap();
        assert_eq!(t2i.asset_facts.conditioning_bytes, language);
        assert_eq!(control.asset_facts.conditioning_bytes, language);
        assert_eq!(
            edit.asset_facts.conditioning_bytes,
            language.checked_add(vision).unwrap()
        );

        let alternate = tmp.path().join("alternate-language-only");
        gen_core_testkit::write_encoder_contract_fixture(&alternate, crate::ENCODER_CONTRACT)
            .unwrap();
        let mut selected = spec.clone();
        selected.text_encoder = Some(WeightsSource::Dir(alternate));
        let selected_language = selected_language_encoder_bytes(&selected, root).unwrap();
        assert_eq!(
            provider_contract("qwen_image", &selected)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            selected_language,
            "T2I must not inherit visual.* from the multimodal base"
        );
        assert_eq!(
            provider_contract("qwen_image_2512_fun_control", &selected)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            selected_language,
            "control must not inherit visual.* from the multimodal base"
        );
        assert_eq!(
            provider_contract("qwen_image_edit", &selected)
                .unwrap()
                .asset_facts
                .conditioning_bytes,
            selected_language.checked_add(vision).unwrap(),
            "Edit must combine the selected language-only tower with the pinned base vision tower"
        );
    }

    fn selection(strategy: MemoryStrategy) -> MemorySelection {
        selection_for_tier(strategy, None)
    }

    fn selection_for_tier(strategy: MemoryStrategy, quant: Option<Quant>) -> MemorySelection {
        let mut parameters = MemoryStrategyParameters::default();
        if matches!(
            strategy,
            MemoryStrategy::BoundedDecode
                | MemoryStrategy::BoundedAttention
                | MemoryStrategy::BoundedTransformerResidency
        ) {
            parameters.decode_tile_edge = Some(DECODE_TILE_EDGE);
            parameters.decode_overlap = Some(DECODE_OVERLAP);
        }
        if matches!(
            strategy,
            MemoryStrategy::BoundedAttention | MemoryStrategy::BoundedTransformerResidency
        ) {
            parameters.attention_chunk_size = Some(ATTENTION_CHUNK_SIZE);
        }
        if strategy == MemoryStrategy::BoundedTransformerResidency {
            parameters.transformer_window_size = Some(DEFAULT_TRANSFORMER_WINDOW as u32);
            parameters.transformer_window_component = Some(TransformerComponent::Dit);
        }
        MemorySelection {
            strategy,
            parameters,
            tier: MemoryNumericTier {
                precision: Precision::Bf16,
                quant,
                component_precision_floors: &[],
            },
        }
    }

    #[test]
    fn qwen_base_and_edit_publish_the_full_candle_ladder() {
        let tmp = tempfile::tempdir().unwrap();
        for id in ["qwen_image", "qwen_image_edit"] {
            let contract = provider_contract(id, &spec(&tmp)).unwrap();
            assert!(contract.conformance_errors().is_empty());
            gen_core_testkit::check_memory_strategy_contract(&contract).unwrap();
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedDecode)
                    .unwrap()
                    .parameters
                    .decode_tile_edges,
                DECODE_TILE_EDGES
            );
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedAttention)
                    .unwrap()
                    .parameters
                    .attention_chunk_sizes,
                [ATTENTION_CHUNK_SIZE]
            );
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_sizes,
                TRANSFORMER_WINDOW_SIZES
            );
        }
    }

    #[test]
    fn plain_edit_admits_all_five_rungs_at_bf16_q4_and_q8() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/qwen-edit".into()));
        spec.load_shape = LoadShape::DeferredMaterialization;
        let contract = crate::route_edit()
            .weights_free_memory_contract(&spec)
            .unwrap();
        for quant in [None, Some(Quant::Q4), Some(Quant::Q8)] {
            for strategy in MemoryStrategy::ALL {
                contract
                    .validate_selection(&selection_for_tier(strategy, quant))
                    .unwrap_or_else(|error| panic!("{quant:?} {strategy:?}: {error}"));
            }
        }
    }

    #[test]
    fn edit_catalog_behavior_fixture_owns_an_exact_base_artifact_receipt() {
        let spec = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let contract = crate::route_edit()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let fixture = registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let exact = fixture
            .load_spec
            .as_ref()
            .expect("route-sensitive fixture must carry its exact load receipt");
        assert!(crate::edit::validate_memory_artifact_recipe(exact).is_ok());
        assert!(matches!(
            registered_safety_check(exact, &contract, &fixture.context),
            MemorySafetyDecision::Accept
        ));
    }

    #[test]
    fn edit_context_rejects_crossed_mode_overlay_and_request_shape() {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/qwen-edit".into()));
        spec.load_shape = LoadShape::DeferredMaterialization;
        let contract = crate::route_edit()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: None,
                component_precision_floors: &[],
            },
            gen_core::MemoryBehaviorRoute {
                mode: MemoryMode::Edit,
                reference_count: 2,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert!(validate_edit_context(&contract, &context, None, false).is_ok());

        context.mode = MemoryMode::Other("character_image".to_owned());
        context.geometry.reference_count = 1;
        assert!(validate_edit_context(&contract, &context, None, false).is_ok());
        // Character Studio pose execution carries exactly [identity, skeleton].
        context.geometry.reference_count = 2;
        assert!(validate_edit_context(&contract, &context, None, false).is_ok());
        context.geometry.reference_count = 5;
        assert!(validate_edit_context(&contract, &context, None, false).is_ok());
        context.mode = MemoryMode::Other("style_variation".to_owned());
        assert!(validate_edit_context(&contract, &context, None, false).is_err());

        context.mode = MemoryMode::TextToImage;
        assert!(validate_edit_context(&contract, &context, None, false).is_err());
        context.mode = MemoryMode::Edit;
        context.geometry.reference_count = 2;
        context.overlay = Some("lora".to_owned());
        assert!(validate_edit_context(&contract, &context, None, false).is_err());
        assert!(validate_edit_context(&contract, &context, None, true).is_ok());
        context.geometry.reference_count = 0;
        context.has_reference = false;
        assert!(validate_edit_context(&contract, &context, None, true).is_err());
        context.geometry.reference_count = 6;
        context.has_reference = true;
        assert!(validate_edit_context(&contract, &context, None, true).is_err());
        context.geometry.reference_count = 2;
        context.use_pid = true;
        assert!(validate_edit_context(&contract, &context, None, true).is_err());
        context.use_pid = false;
        context.has_phases = true;
        assert!(validate_edit_context(&contract, &context, None, true).is_err());
        context.has_phases = false;
        context.selection.tier.quant = Some(Quant::Q8);
        assert!(validate_edit_context(&contract, &context, Some(Quant::Q4), true).is_err());
        context.selection.tier.quant = None;
        context.load_shape = LoadShape::EagerMaterialization;
        assert!(validate_edit_context(&contract, &context, None, true).is_err());
    }

    #[test]
    fn evidence_identity_and_tier_match_the_executable_contract_and_packed_snapshot() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp
            .path()
            .join("models--SceneWorks--qwen-image-edit-2511-mlx")
            .join("snapshots")
            .join("0dfbf3a018bcee42d77de14494c35f97a7531def")
            .join("q4");
        let transformer = root.join("transformer");
        std::fs::create_dir_all(&transformer).unwrap();
        std::fs::write(
            transformer.join("config.json"),
            br#"{"quantization":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();
        gen_core_testkit::write_multimodal_encoder_contract_fixture(
            &root.join("text_encoder"),
            crate::ENCODER_CONTRACT,
            crate::VISION_ENCODER_CONTRACT,
        )
        .unwrap();
        let t2i = LoadSpec::new(WeightsSource::Dir(root.clone()));
        let edit = LoadSpec::new(WeightsSource::Dir(root))
            .with_quant(Quant::Q4)
            .with_resolved_route(crate::edit::EDIT_2511_BASE_ROUTE);

        for (provider_id, spec) in [("qwen_image", &t2i), ("qwen_image_edit", &edit)] {
            let contract = provider_contract(provider_id, spec).unwrap();
            let (identity, tier) = evidence_identity_and_tier(provider_id, spec).unwrap();
            assert_eq!(identity, contract.calibration.unwrap());
            assert_eq!(identity.fingerprint, CALIBRATION_FINGERPRINT);
            assert_eq!(tier.precision, Precision::Bf16);
            assert_eq!(tier.quant, Some(Quant::Q4));
        }
    }

    #[test]
    fn weights_free_behavior_configures_and_finishes_the_exact_request_scope() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract("qwen_image_edit", &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .into_iter()
        .next()
        .unwrap();
        fixture.context.selection.parameters.transformer_window_size = Some(4);
        let mut scope =
            registered_begin_request("qwen_image_edit", &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
        let admitted_request = fixture.request.clone();
        scope.configure_request(&mut fixture.request).unwrap();
        assert_eq!(
            fixture.request.memory,
            contract.generation_memory(&fixture.context.selection)
        );
        let mut missing_reference = admitted_request.clone();
        missing_reference.conditioning.clear();
        assert!(scope.configure_request(&mut missing_reference).is_err());
        let mut extra_reference = admitted_request;
        let duplicate_reference = extra_reference.conditioning[0].clone();
        extra_reference.conditioning.push(duplicate_reference);
        assert!(scope.configure_request(&mut extra_reference).is_err());
        let mut wrong_decode_geometry = fixture.context.geometry;
        wrong_decode_geometry.reference_count = 0;
        assert!(scope
            .configure_decode(DECODE_TILE_EDGE, DECODE_OVERLAP, wrong_decode_geometry)
            .is_err());
        assert!(scope
            .configure_decode(DECODE_TILE_EDGE, DECODE_OVERLAP, fixture.context.geometry)
            .is_ok());
        assert!(scope.materialize_transformer_window(1, 4).is_err());
        assert!(scope.materialize_transformer_window(0, 4).is_ok());
        scope.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(scope.finish(MemoryRunOutcome::Complete).is_err());
    }

    #[test]
    fn stale_calibration_fingerprint_is_rejected_before_execution() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract("qwen_image", &spec).unwrap();
        let mut fixture =
            registered_valid_fixture(&spec, &contract, MemoryStrategy::BoundedAttention)
                .unwrap()
                .pop()
                .unwrap();
        fixture.context.calibration_fingerprint = "stale-qwen-calibration".into();
        assert!(matches!(
            registered_safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn every_optimized_selection_is_staged_and_exactly_parameterized() {
        let tmp = tempfile::tempdir().unwrap();
        let contract = provider_contract("qwen_image", &spec(&tmp)).unwrap();
        for strategy in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            let selection = selection(strategy);
            contract.validate_selection(&selection).unwrap();
            let memory = contract.generation_memory(&selection).unwrap();
            assert!(memory.stage_residency);
            assert_eq!(
                memory.tile_vae_decode,
                matches!(
                    strategy,
                    MemoryStrategy::BoundedDecode
                        | MemoryStrategy::BoundedAttention
                        | MemoryStrategy::BoundedTransformerResidency
                )
            );
            assert_eq!(
                memory.chunk_attention,
                matches!(
                    strategy,
                    MemoryStrategy::BoundedAttention | MemoryStrategy::BoundedTransformerResidency
                )
            );
        }

        let mut rejected = selection(MemoryStrategy::BoundedDecode);
        rejected.parameters.decode_overlap = Some(REJECTED_SUB_512_OVERLAP);
        assert!(contract.validate_selection(&rejected).is_err());
    }

    /// sc-24163 review: a PEFT-stamped **low-rank** LoKr on the edit stack is priced at what
    /// `install_additive` holds, not its stored elements. `LokrFactors::build` materializes
    /// `w2 = w2_a·w2_b` to its full `[b, d]` in f32 and the bf16 forward caches `w1` and `w2ᵀ` at
    /// bf16. The installed f32 bytes are read off the real build; the bf16 copies are its two
    /// factors at 2 bytes.
    ///
    /// *Mutations that red this:* the edit route pricing at a 4-byte compute width, or LoKr
    /// tensors priced per stored element.
    #[test]
    fn a_low_rank_lokr_on_the_edit_stack_is_priced_at_its_installed_factors() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        let tmp = tempfile::tempdir().unwrap();
        let dev = Device::Cpu;
        let target = "transformer.transformer_blocks.0.attn.to_q";
        let bf16 = |shape: (usize, usize)| Tensor::ones(shape, DType::BF16, &dev).unwrap();
        // w1 [4, 8] ⊗ w2 [768, 384] = [3072, 3072], with a rank-4 w2 (4608 stored elements against
        // 294,912 materialized).
        let (w1, w2_a, w2_b) = (bf16((4, 8)), bf16((768, 4)), bf16((4, 384)));
        let lokr = tmp.path().join("lokr.safetensors");
        safetensors::serialize_to_file(
            [
                (format!("{target}.lokr_w1"), w1.clone()),
                (format!("{target}.lokr_w2_a"), w2_a.clone()),
                (format!("{target}.lokr_w2_b"), w2_b.clone()),
            ],
            Some(std::collections::HashMap::from([
                ("networkType".to_string(), "lokr".to_string()),
                ("rank".to_string(), "4".to_string()),
                ("alpha".to_string(), "4".to_string()),
            ])),
            &lokr,
        )
        .unwrap();
        let mut adapted = spec(&tmp);
        adapted.adapters.push(gen_core::AdapterSpec::new(
            lokr,
            1.0,
            gen_core::AdapterKind::Lokr,
        ));
        adapted.prepare_file_sources().unwrap();
        let contract = provider_contract("qwen_image_edit", &adapted).unwrap();
        let factors = candle_gen::quant::LokrFactors::build(
            1.0,
            (3072, 3072),
            Some(&w1),
            None,
            None,
            None,
            None,
            Some(&w2_a),
            Some(&w2_b),
        )
        .unwrap()
        .expect("the factors reconstruct to_q");
        let installed = factors.resident_f32_bytes() as u64 + (4 * 8 + 768 * 384) * 2;
        assert_eq!(contract.asset_facts.overlay_bytes, installed);
        let stored = (4 * 8 + 768 * 4 + 4 * 384) * (4 + 2);
        assert!(contract.asset_facts.overlay_bytes > 20 * stored);
    }

    #[test]
    fn adapters_and_eager_loads_do_not_overstate_block_streaming() {
        let tmp = tempfile::tempdir().unwrap();
        let mut adapted = spec(&tmp);
        let adapter = tmp.path().join("user.safetensors");
        write_typed_safetensors(
            &adapter,
            &[(
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                "BF16",
                &[1],
                2,
            )],
        );
        adapted.adapters.push(gen_core::AdapterSpec::new(
            adapter,
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        adapted.prepare_file_sources().unwrap();
        // sc-24163: one bf16 factor element, installed as f32 (4) plus its bf16 forward copy (2).
        // The file length, header included, is no longer what is priced.
        let adapted_bytes = 4 + 2;
        let adapted_contract = provider_contract("qwen_image_edit", &adapted).unwrap();
        assert_eq!(adapted_contract.asset_facts.overlay_bytes, adapted_bytes);

        let mut lightning = spec(&tmp);
        lightning.resolved_route = Some(crate::edit::EDIT_2511_LIGHTNING_ROUTE.to_owned());
        let lightning_path = tmp
            .path()
            .join("models--lightx2v--Qwen-Image-Edit-2511-Lightning")
            .join("snapshots")
            .join("d74eba145674fd7e31b949324e148e21e7118abd")
            .join("Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors");
        std::fs::create_dir_all(lightning_path.parent().unwrap()).unwrap();
        write_typed_safetensors(
            &lightning_path,
            &[(
                "transformer.transformer_blocks.0.attn.to_q.lora_A.weight",
                "BF16",
                &[1],
                2,
            )],
        );
        lightning.adapters.push(gen_core::AdapterSpec::new(
            lightning_path,
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        lightning.prepare_file_sources().unwrap();
        let lightning_bytes = 4 + 2;
        let lightning_contract = provider_contract("qwen_image_edit", &lightning).unwrap();
        assert_eq!(
            lightning_contract.asset_facts.overlay_bytes,
            lightning_bytes
        );
        let mut eager = spec(&tmp);
        eager.load_shape = LoadShape::EagerMaterialization;
        for candidate in [adapted, lightning, eager] {
            let contract = provider_contract("qwen_image_edit", &candidate).unwrap();
            assert!(
                contract.conformance_errors().is_empty(),
                "{:?}",
                contract.conformance_errors()
            );
            assert_eq!(
                contract.auxiliary_resident_bytes(),
                contract.asset_facts.overlay_bytes
            );
            assert_eq!(
                contract.total_resident_bytes(),
                contract.asset_facts.base_bytes + contract.asset_facts.overlay_bytes
            );
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Missing
            );
        }
    }
}
