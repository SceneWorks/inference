//! The production LTX-2.5 distilled Candle memory registration (SC-18797).
//!
//! This stays separate from the released LTX-2.3 q4 contract in [`crate::memory_strategy`]. The
//! registry, loaded generator, shared Candle request scope, and split transformer materializer all
//! consume this declaration. Removing any one of those links makes the reachability tests fail.

use std::path::{Path, PathBuf};

use candle_gen::candle_core::Device;
#[cfg(any(feature = "cuda", test))]
use candle_gen::gen_core::RouteMemoryDerivationMode;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadSpec, MemoryAssetFacts, MemoryBehaviorFixture,
    MemoryBehaviorRoute, MemoryComponentKind, MemoryComponentResidency, MemoryFormulaVariable,
    MemoryMode, MemoryNumericTier, MemoryProviderContract, MemoryResidentComponent,
    MemoryRunContext, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, Quant,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteCudaCapabilityMode, RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{LoadShape, OffloadPolicy};
use gen_core_ltx::LtxComponent;

use crate::config::DEFAULT_FRAMES;
use crate::memory_strategy::{DECODE_OVERLAP, DECODE_TILE_EDGES};

/// The Candle LTX-2.5 engine id; never alias the released LTX-2.3 route.
pub const LTX_2_5_DISTILLED_MODEL_ID: &str = "ltx_2_5_distilled";

/// Distinguishable 48-block-window candidates. `48` is absent because it bounds nothing.
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8, 16];

/// One AV block owns both audio and video attention, but not the separate Gemma-4 encoder.
pub const TRANSFORMER_WINDOW_COMPONENT: TransformerComponent = TransformerComponent::Dit;

/// Shared attention score-budget candidates, in score elements per chunk.
pub const ATTENTION_CHUNK_SIZES: &[u32] = &[67_108_864, 16_777_216];

const CALIBRATION_FINGERPRINT: &str = "sc-18797-ltx-2-5-candle-ladder-v1";
const CANDLE_REGISTRY_CALIBRATION_FINGERPRINT: &str = "sc-18797-ltx-2-5-candle-registry-v1";

/// Request-local split-transformer construction choices after exact contract validation.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub(crate) struct TransformerExecution {
    pub attention_chunk_size: Option<u32>,
    pub transformer_window_size: Option<u32>,
}

impl TransformerExecution {
    pub fn is_streamed(self) -> bool {
        self.transformer_window_size.is_some()
    }
}

fn uses_diffusion_decoder(spec: &LoadSpec) -> bool {
    spec.components
        .contains_key(LtxComponent::DiffusionVideoVae.id())
}

fn collect_safetensors(path: &Path, files: &mut Vec<PathBuf>) -> gen_core::Result<()> {
    let metadata = std::fs::metadata(path)?;
    if metadata.is_file() {
        if path.extension().and_then(|extension| extension.to_str()) == Some("safetensors") {
            files.push(path.to_path_buf());
        }
        return Ok(());
    }
    if !metadata.is_dir() {
        return Err(gen_core::Error::Unsupported(format!(
            "{LTX_2_5_DISTILLED_MODEL_ID}: component source is neither a file nor directory: {}",
            path.display()
        )));
    }
    let mut children = std::fs::read_dir(path)?
        .map(|entry| entry.map(|entry| entry.path()))
        .collect::<Result<Vec<_>, _>>()?;
    children.sort();
    for child in children {
        collect_safetensors(&child, files)?;
    }
    Ok(())
}

/// Count the exact tensor payload a component materializes: floating tensors at the component's
/// runtime width and packed integer codes at their physical stored width. This uses only headers;
/// no model tensor is allocated while the generator publishes its loaded contract.
///
/// The per-tensor rule is the shared [`gen_core::materialized_header_bytes`] — one copy of the
/// `is_float` / `materialized_bytes` / `data_bytes` split, not a local restatement (SC-22667
/// review). What stays local is the file walk (`collect_safetensors`, which accepts a single file
/// or a directory and sorts deterministically) and the zero-byte refusal below.
fn required_component_bytes(path: &Path, float_width: u64, label: &str) -> gen_core::Result<u64> {
    let mut files = Vec::new();
    collect_safetensors(path, &mut files)?;
    let bytes = files.into_iter().try_fold(0_u64, |total, file| {
        let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(&file)?;
        let file_bytes = gen_core::materialized_header_bytes(&headers, float_width, &file)?;
        total.checked_add(file_bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: {label} file byte total overflows u64"
            ))
        })
    })?;
    if bytes == 0 {
        return Err(gen_core::Error::Unsupported(format!(
            "{LTX_2_5_DISTILLED_MODEL_ID}: {label} at {} has no countable safetensors tensor bytes",
            path.display()
        )));
    }
    Ok(bytes)
}

fn optional_component_bytes(path: &Path, float_width: u64, label: &str) -> gen_core::Result<u64> {
    if path.exists() {
        required_component_bytes(path, float_width, label)
    } else {
        Ok(0)
    }
}

fn checked_sum(label: &str, values: impl IntoIterator<Item = u64>) -> gen_core::Result<u64> {
    gen_core::checked_byte_total(LTX_2_5_DISTILLED_MODEL_ID, label, values)
}

struct SplitWeightBytes {
    text_encoder: u64,
    conditioning_aux: u64,
    transformer: u64,
    decoder: u64,
}

fn split_weight_bytes(
    spec: &LoadSpec,
    bundle: &gen_core_ltx::ltx_checkpoint::LtxBundle,
) -> gen_core::Result<SplitWeightBytes> {
    let video_component = crate::ltx25_video_component(uses_diffusion_decoder(spec));
    let component_path = |component| bundle.require(component).map(|resolved| resolved.path());
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root.as_path(),
        WeightsSource::File(path) => path.parent().unwrap_or_else(|| std::path::Path::new(".")),
    };
    let video_path = component_path(video_component)?;
    let encoder_path = crate::ltx25_encoder_path(root, video_component, video_path);
    let transformer_path = component_path(LtxComponent::Transformer)?;
    let connector_path = transformer_path.with_file_name("connector.safetensors");
    let separate_encoder = (encoder_path != video_path)
        .then(|| required_component_bytes(&encoder_path, 4, "video VAE encoder"))
        .transpose()?
        .unwrap_or(0);

    let text_encoder = required_component_bytes(
        component_path(LtxComponent::TextEncoder)?,
        2,
        "Gemma-4 text encoder",
    )?;
    let conditioning_aux = checked_sum(
        "conditioning auxiliary components",
        [
            optional_component_bytes(&connector_path, 2, "audio/video connector")?,
            separate_encoder,
            required_component_bytes(
                component_path(LtxComponent::DurationHead)?,
                4,
                "duration head",
            )?,
        ],
    )?;
    let transformer_bytes = checked_sum(
        "transformer component",
        [
            required_component_bytes(transformer_path, 2, "AV transformer")?,
            required_component_bytes(
                component_path(LtxComponent::SpatialUpsampler)?,
                4,
                "spatial upsampler",
            )?,
            required_component_bytes(
                component_path(LtxComponent::TemporalUpsampler)?,
                4,
                "temporal upsampler",
            )?,
        ],
    )?;
    let audio_path = component_path(LtxComponent::AudioVae)?;
    // SC-22667 (E1): on a **converted** tier the vocoder is its own file beside the audio VAE.
    // `lib.rs` requires it there (`ltx_2_5: converted tier is missing vocoder.safetensors beside
    // …`) and opens it at `VAE_DTYPE`. `LtxComponent::AudioVae` names one file carrying both the
    // `audio_vae` and `vocoder` config sections, which is true of the **bundle** layout and only
    // there — so charging that component alone left the whole vocoder resident and unpriced on
    // every converted tier.
    //
    // The gate is the loader's own gate, `Ltx25Tier::detect(root).is_some()` — the exact predicate
    // `lib.rs` branches on (`converted_tier.is_some()`) — and under it the term is **required**, as
    // the loader requires the file (SC-22667 review): a converted tier missing the sibling errors
    // here as it errors there, instead of silently pricing 0 for a load that will refuse, and a
    // bundle with a stray sibling file is not charged for a vocoder it never opens.
    let converted_tier = crate::tier::Ltx25Tier::detect(root)
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
    let vocoder_bytes = match converted_tier {
        Some(_) => {
            let vocoder_path = audio_path.with_file_name("vocoder.safetensors");
            if !vocoder_path.is_file() {
                // The loader's own refusal, word for word, so admission and load disagree on nothing.
                return Err(gen_core::Error::Unsupported(format!(
                    "{LTX_2_5_DISTILLED_MODEL_ID}: converted tier is missing vocoder.safetensors \
                     beside {}",
                    audio_path.display()
                )));
            }
            required_component_bytes(&vocoder_path, 4, "converted-tier vocoder")?
        }
        None => 0,
    };
    let decoder_bytes = checked_sum(
        "decoder component",
        [
            required_component_bytes(video_path, 4, "selected video decoder")?,
            required_component_bytes(audio_path, 4, "audio VAE")?,
            vocoder_bytes,
        ],
    )?;
    Ok(SplitWeightBytes {
        text_encoder,
        conditioning_aux,
        transformer: transformer_bytes,
        decoder: decoder_bytes,
    })
}

/// Provider-owned base weight floor for the worker's pre-load admission. Resolve the same bundle
/// and price the same materialized widths as the loaded contract. The worker charges adapters
/// separately, so the footprint partitions only the base weights.
pub(crate) fn component_footprint(
    spec: &LoadSpec,
) -> gen_core::Result<gen_core::PerComponentBytes> {
    let bundle = crate::bundle::resolve_split_bundle(spec)?;
    let weights = split_weight_bytes(spec, &bundle)?;
    Ok(gen_core::PerComponentBytes {
        text_encoder: weights.text_encoder,
        dit: checked_sum(
            "transformer and auxiliary components",
            [weights.transformer, weights.conditioning_aux],
        )?,
        vae: weights.decoder,
    })
}

fn exact_load_receipt(
    spec: &LoadSpec,
    bundle: &gen_core_ltx::ltx_checkpoint::LtxBundle,
) -> gen_core::Result<MemoryAssetFacts> {
    let weights = split_weight_bytes(spec, bundle)?;
    let conditioning_bytes = checked_sum(
        "conditioning component",
        [weights.text_encoder, weights.conditioning_aux],
    )?;
    let transformer_bytes = weights.transformer;
    let decoder_bytes = weights.decoder;
    // The installer retains both LoRA factors in F32, including the shipped BF16 Dev adapter.
    let overlay_bytes = spec.adapters.iter().try_fold(0_u64, |total, adapter| {
        total
            .checked_add(required_component_bytes(&adapter.path, 4, "adapter")?)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!(
                    "{LTX_2_5_DISTILLED_MODEL_ID}: adapter byte total overflows u64"
                ))
            })
    })?;
    let base_bytes = checked_sum(
        "base component",
        [conditioning_bytes, transformer_bytes, decoder_bytes],
    )?;
    Ok(MemoryAssetFacts {
        base_bytes,
        conditioning_bytes,
        transformer_bytes,
        decoder_bytes,
        overlay_bytes,
    })
}

/// Build one LTX-2.5 Candle contract from an already resolved physical receipt. Rung 3 executes
/// through `candle_gen::sdpa_budgeted_bhsd`; rung 4 executes through Candle's binding over
/// `gen_core::block_window`; bounded decode is declared only for the convolutional VAE route.
/// Snapshot-gated architecture facts for the LTX-2.5 route (epic SC-22657, E2).
///
/// Unlike LTX-2.3, this route's loader genuinely *reads* its geometry: `lib.rs` builds the DiT from
/// [`crate::config::AvConfig::from_bundle`], which parses the transformer component's safetensors
/// `__metadata__["config"]["transformer"]` section (`num_attention_heads`, `attention_head_dim`,
/// `num_layers`) and keeps the [`crate::config::AvConfig::ltx_2_3`] value for any key the section
/// omits. Passing the resolved bundle through means this publishes what the checkpoint actually
/// says, not a dimension asserted from the model id; a bundle-free call falls back to
/// [`crate::config::AvConfig::ltx_2_5`], which is the same 48/32/128 the loader would fall back to
/// (that preset's video half IS [`crate::config::TransformerConfig::ltx_2_3`]'s, and `ltx_2_3` is
/// the per-key fallback base `from_transformer_config` starts from).
///
/// A bundle that FAILS to parse publishes `None` for the three trunk axes (epic SC-22657, E2). It
/// used to publish the 2.5 preset, which described a load that cannot happen: `lib.rs`'s
/// `AvConfig::from_bundle(&bundle)?` refuses that bundle outright, so there is no geometry for a
/// preset to stand in for — and the preset was not even what the loader would have fallen back to.
/// Structurally unknowable is `None`, never a guess.
///
/// `patch_size` is `None` for the same structural reason as 2.3: LTX patchifies inside the causal
/// video autoencoder, not in the DiT (`patchify_proj` is a per-token `Linear(128 -> 4096)` over the
/// already flattened `[B, S, 128]` latent).
///
/// A weights-free contract (no bundle, and a sentinel weights path that is not on disk) publishes
/// `MemoryArchitectureFacts::default()`.
fn architecture_facts(
    spec: &LoadSpec,
    bundle: Option<&gen_core_ltx::ltx_checkpoint::LtxBundle>,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    if af::snapshot_root(spec).is_none() {
        return gen_core::MemoryArchitectureFacts::default();
    }
    let video = match bundle {
        // Parsed: the exact section the loader reads. Refused: no trunk axis is knowable.
        Some(bundle) => crate::config::AvConfig::from_bundle(bundle)
            .ok()
            .map(|config| config.video),
        // Not yet resolved to a bundle: the preset the loader's own per-key base agrees with.
        None => Some(crate::config::AvConfig::ltx_2_5().video),
    };
    gen_core::MemoryArchitectureFacts {
        attention_heads: video
            .as_ref()
            .and_then(|video| af::declared(video.num_heads)),
        // `attention_head_dim` is declared by the config section itself, never divided out of a
        // hidden size.
        head_dim: video
            .as_ref()
            .and_then(|video| af::declared(video.head_dim)),
        transformer_blocks: video
            .as_ref()
            .and_then(|video| af::declared(video.num_layers)),
        // Structurally absent: LTX patchifies inside the causal video autoencoder, not in the DiT.
        patch_size: None,
        latent_channels: af::declared(crate::config::LATENT_CHANNELS),
        vae_spatial_scale: af::declared(crate::config::SPATIAL_SCALE),
        vae_temporal_scale: af::declared(crate::config::TEMPORAL_SCALE),
        // `lib.rs: DIT_DTYPE = DType::BF16`.
        activation_dtype_width: af::dtype_width(crate::DIT_DTYPE),
        attention_score_budget_elements: None,
    }
}

const LTX_2_5_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const LTX_2_5_WINDOW_COMPONENTS: &[TransformerComponent] = &[TRANSFORMER_WINDOW_COMPONENT];
const LTX_2_5_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
];

/// Declarative [`RouteMemoryContractSpec`] for Candle `ltx_2_5_distilled` (`SW-7013`).
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Disabled,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: LTX_2_5_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: Some("diffusion_video_vae"),
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: LTX_2_5_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::StagedSequential,
            require_streamable_weight_plan: false,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        default_engagement_exclusions: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: LTX_2_5_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_decode_tile_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            formula_phases_override: None,
            static_resident_components: &[],
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(CANDLE_REGISTRY_CALIBRATION_FINGERPRINT),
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
        pinned_load_shape: None,
        lifecycle_phases_override: None,
    }
}

pub(crate) fn snapshot_architecture_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    architecture_facts(spec, None)
}

fn runtime_facts_for_bundle(
    spec: &LoadSpec,
    bundle: &gen_core_ltx::ltx_checkpoint::LtxBundle,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let asset_facts = exact_load_receipt(spec, bundle)?;
    // The Dev refinement adapter remains an auxiliary resident stack. Keep
    // its existing F32 byte accounting separate from the base component envelope.
    let resident_components = (asset_facts.overlay_bytes > 0)
        .then(|| MemoryResidentComponent {
            id: "adapter_stack".to_owned(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: asset_facts.overlay_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        })
        .into_iter()
        .collect();
    Ok(RouteMemoryRuntimeFacts {
        asset_facts,
        resident_components,
        replace_resident_components: true,
        architecture_facts_override: Some(architecture_facts(spec, Some(bundle))),
        ..Default::default()
    })
}

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let bundle = crate::bundle::resolve_split_bundle(spec)?;
    runtime_facts_for_bundle(spec, &bundle)
}

/// Build the exact production contract by resolving and sizing every component the selected route
/// can materialize. Missing weights are an error here.
pub fn memory_strategy_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ltx_2_5().memory_contract_for_route(spec)
}

#[cfg(feature = "cuda")]
fn memory_strategy_contract_for_bundle(
    spec: &LoadSpec,
    bundle: &gen_core_ltx::ltx_checkpoint::LtxBundle,
) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ltx_2_5().derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        runtime_facts_for_bundle(spec, bundle)?,
    )
}

fn weights_free_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ltx_2_5().weights_free_memory_contract(spec)
}

/// Bind a shared selection to the exact numeric tier the provider loaded.
pub fn resolved_numeric_tier(spec: &LoadSpec) -> gen_core::Result<MemoryNumericTier> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root,
        WeightsSource::File(path) => {
            return Err(gen_core::Error::Unsupported(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: physical numeric-tier resolution requires a split bundle directory, got {}",
                path.display()
            )))
        }
    };
    let manifest_path = root.join(crate::tier::TIER_MANIFEST_FILE);
    let quant = if manifest_path.is_file() {
        let tier = crate::tier::Ltx25Tier::detect(root)
            .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "{LTX_2_5_DISTILLED_MODEL_ID}: {} does not declare an LTX-2.5 converted tier",
                    manifest_path.display()
                ))
            })?;
        let manifest = tier.manifest();
        let physical = match (manifest.quantized, manifest.quant.bits, manifest.tier.as_str()) {
            (false, _, "bf16") => None,
            (true, 4, "q4") => Some(Quant::Q4),
            (true, 8, "q8") => Some(Quant::Q8),
            _ => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{LTX_2_5_DISTILLED_MODEL_ID}: split_model.json tier {:?}, quantized={}, bits={} is contradictory or unsupported",
                    manifest.tier, manifest.quantized, manifest.quant.bits
                )))
            }
        };
        if spec.quantize != physical {
            return Err(gen_core::Error::Unsupported(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: requested quant tier {:?} disagrees with split_model.json tier {physical:?}",
                spec.quantize
            )));
        }
        physical
    } else {
        // Weights-free fixtures have no files and use the explicit selector as their synthetic
        // tier axis. Raw upstream split bundles likewise carry no converted-tier manifest.
        spec.quantize
    };
    Ok(MemoryNumericTier {
        precision: spec.precision,
        quant,
        component_precision_floors: &[],
    })
}

#[cfg(feature = "cuda")]
pub(crate) fn contract_for_loaded(
    spec: &LoadSpec,
    bundle: &gen_core_ltx::ltx_checkpoint::LtxBundle,
) -> gen_core::Result<(MemoryProviderContract, MemoryNumericTier)> {
    Ok((
        memory_strategy_contract_for_bundle(spec, bundle)?,
        resolved_numeric_tier(spec)?,
    ))
}

fn validate_decode(edge: Option<u32>, overlap: Option<u32>) -> gen_core::Result<()> {
    candle_gen::request_scope::validate_r2_decode_domain(
        LTX_2_5_DISTILLED_MODEL_ID,
        &gen_core::LTX_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

pub(crate) fn safety_check(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    expected_overlay: Option<&str>,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let route_gate = || {
        if context.use_pid || context.has_phases {
            return Err(gen_core::Error::Unsupported(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: memory admission does not cover PiD or phased requests"
            )));
        }
        if context.overlay.as_deref() != expected_overlay {
            return Err(gen_core::Error::Unsupported(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: request overlay {:?} does not match the loaded adapter stack {:?}",
                context.overlay, expected_overlay
            )));
        }
        if contract.engages_selection(&context.selection, MemoryStrategy::BoundedDecode) {
            validate_decode(
                context.selection.parameters.decode_tile_edge,
                context.selection.parameters.decode_overlap,
            )?;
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

/// Whether `contract` is exactly the contract this registration resolves for `spec`: the
/// weights-free registry witness when it carries the registry calibration, otherwise the
/// production contract. Registry admission and `begin_request` share this one predicate
/// (sc-27307): `begin_request` used to accept only the weights-free witness, so a production
/// contract the registry safety check admitted was refused when its scope began.
fn registered_contract_matches(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<bool> {
    let fixture = contract
        .calibration
        .as_ref()
        .is_some_and(|identity| identity.fingerprint == CANDLE_REGISTRY_CALIBRATION_FINGERPRINT);
    let expected = if fixture {
        weights_free_contract(spec)?
    } else {
        memory_strategy_contract(spec)?
    };
    Ok(expected == *contract)
}

fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    match registered_contract_matches(spec, contract) {
        Ok(true) => match resolved_numeric_tier(spec) {
            Ok(tier) => safety_check(
                contract,
                tier,
                gen_core::adapter_stack_identity(&spec.adapters).as_deref(),
                context,
            ),
            Err(error) => MemorySafetyDecision::rejected(error),
        },
        Ok(false) => MemorySafetyDecision::Reject {
            reason: format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: caller contract differs from the exact registered load contract"
            ),
        },
        Err(error) => MemorySafetyDecision::rejected(error),
    }
}

pub(crate) fn prepare_execution(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    expected_overlay: Option<&str>,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if let MemorySafetyDecision::Reject { reason } =
        safety_check(contract, loaded_tier, expected_overlay, context)
    {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let lifetimes = candle_gen::residency::ComponentLifetimes::from_residency_surface(
        &crate::route_ltx_2_5().structure.residency,
    );
    let mut plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        LTX_2_5_DISTILLED_MODEL_ID,
        device,
        contract,
        context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(DEFAULT_FRAMES)
    .with_transformer_blocks(48)?;
    if contract.engages_selection(&context.selection, MemoryStrategy::BoundedAttention) {
        plan.execution = plan
            .execution
            .with_attention_chunk_size(context.selection.parameters.attention_chunk_size);
    }
    if contract.engages_selection(
        &context.selection,
        MemoryStrategy::BoundedTransformerResidency,
    ) {
        plan.execution = plan
            .execution
            .with_transformer_window(context.selection.parameters.transformer_window_size);
    }
    Ok(Some(plan.into_handle()))
}

fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    match registered_contract_matches(spec, contract) {
        Ok(true) => prepare_execution(
            contract,
            resolved_numeric_tier(spec)?,
            gen_core::adapter_stack_identity(&spec.adapters).as_deref(),
            Device::Cpu,
            context,
        ),
        Ok(false) => Err(gen_core::Error::Unsupported(format!(
            "{LTX_2_5_DISTILLED_MODEL_ID}: caller contract differs from the exact registered load contract"
        ))),
        Err(error) => Err(error),
    }
}

fn registered_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized()
        || !matches!(
            contract
                .capability(strategy)
                .map(|capability| &capability.support),
            Some(MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        resolved_numeric_tier(spec)?,
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("text_to_video".to_owned()),
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.geometry.width = 512;
    context.geometry.height = 512;
    context.geometry.frames = 17;
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request = GenerationRequest {
        prompt: "weights-free Candle LTX-2.5 memory behavior".to_owned(),
        width: 512,
        height: 512,
        frames: Some(17),
        ..Default::default()
    };
    Ok(vec![fixture.with_load_spec(spec.clone())])
}

/// The production Candle LTX-2.5 memory registration.
pub(crate) const LTX_2_5_DISTILLED_MEMORY_REGISTRATION: gen_core::MemoryRegistration =
    gen_core::MemoryRegistration {
        provider_id: LTX_2_5_DISTILLED_MODEL_ID,
        contract: memory_strategy_contract,
        safety_check: registered_safety_check,
    };

pub(crate) const fn ltx_2_5_distilled_memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: LTX_2_5_DISTILLED_MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(spec, contract, context)
        },
    }
}

/// Validate and resolve request-local transformer loader choices. Both `Generator::validate` and
/// the component constructors call this, so a direct trait caller cannot bypass the shared
/// request scope with an unadvertised value.
pub(crate) fn transformer_execution(
    request: &GenerationRequest,
    contract: Option<&MemoryProviderContract>,
    use_diffusion_decoder: bool,
) -> gen_core::Result<TransformerExecution> {
    transformer_execution_for_provider(
        LTX_2_5_DISTILLED_MODEL_ID,
        request,
        contract,
        use_diffusion_decoder,
    )
}

pub(crate) fn transformer_execution_for_provider(
    provider_id: &str,
    request: &GenerationRequest,
    contract: Option<&MemoryProviderContract>,
    use_diffusion_decoder: bool,
) -> gen_core::Result<TransformerExecution> {
    let Some(memory) = request.memory else {
        return Ok(TransformerExecution::default());
    };
    let claims_ladder = memory.stage_residency
        || memory.tile_vae_decode
        || memory.chunk_attention
        || memory.stream_transformer_blocks
        || memory.decode_tile_edge.is_some()
        || memory.decode_overlap.is_some()
        || memory.attention_chunk_size.is_some()
        || memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some();
    let contract = match (claims_ladder, contract) {
        (false, _) => return Ok(TransformerExecution::default()),
        (true, Some(contract)) => contract,
        (true, None) => {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: loaded route has no CUDA memory-strategy contract"
            )))
        }
    };

    let implemented = |strategy| {
        matches!(
            contract
                .capability(strategy)
                .map(|capability| &capability.support),
            Some(MemoryStrategySupport::Implemented)
        )
    };
    if memory.stage_residency && !implemented(MemoryStrategy::StagedResidency) {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: staged residency is not implemented by this loaded route"
        )));
    }
    if memory.tile_vae_decode {
        if use_diffusion_decoder || !implemented(MemoryStrategy::BoundedDecode) {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: request-selected bounded decode is available only on the convolutional VAE route"
            )));
        }
        validate_decode(memory.decode_tile_edge, memory.decode_overlap)?;
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{provider_id}: decode parameters were supplied without bounded decode"
        )));
    }

    let attention_chunk_size = if memory.chunk_attention {
        let chunk = memory.attention_chunk_size.ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{provider_id}: bounded attention requires a selected chunk size"
            ))
        })?;
        if !implemented(MemoryStrategy::BoundedAttention) || !ATTENTION_CHUNK_SIZES.contains(&chunk)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention chunk {chunk} is outside the published domain"
            )));
        }
        Some(chunk)
    } else {
        if memory.attention_chunk_size.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: attention chunk supplied without bounded attention"
            )));
        }
        None
    };

    let transformer_window_size = if memory.stream_transformer_blocks {
        let window = memory.transformer_window_size.ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{provider_id}: streamed transformer requires a selected window size"
            ))
        })?;
        let component = memory
            .transformer_window_component
            .unwrap_or(TransformerComponent::Dit);
        if component != TRANSFORMER_WINDOW_COMPONENT {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window component {component:?} is not the published AV DiT scope"
            )));
        }
        if !implemented(MemoryStrategy::BoundedTransformerResidency)
            || !TRANSFORMER_WINDOW_SIZES.contains(&window)
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window {window} is outside the loaded route's published domain"
            )));
        }
        Some(window)
    } else {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: transformer window parameters were supplied without streamed transformer blocks"
            )));
        }
        None
    };

    Ok(TransformerExecution {
        attention_chunk_size,
        transformer_window_size,
    })
}

pub(crate) fn selected_decode_cap(
    request: &GenerationRequest,
    use_diffusion_decoder: bool,
) -> gen_core::Result<Option<(u32, u32)>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{LTX_2_5_DISTILLED_MODEL_ID}: decode parameters were supplied without bounded decode"
            )));
        }
        return Ok(None);
    }
    if use_diffusion_decoder {
        return Err(gen_core::Error::Unsupported(format!(
            "{LTX_2_5_DISTILLED_MODEL_ID}: DiffVAE uses its automatic budgeted route and does not accept convolutional tile parameters"
        )));
    }
    validate_decode(memory.decode_tile_edge, memory.decode_overlap)?;
    Ok(Some((
        memory.decode_tile_edge.expect("validated"),
        memory.decode_overlap.expect("validated"),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{AdapterKind, AdapterSpec, Quant};

    fn write_safetensors(path: &Path, metadata: &[(&str, &str)], elements: usize) {
        let metadata = metadata
            .iter()
            .map(|(key, value)| format!("{}:{}", serde_json::json!(key), serde_json::json!(value)))
            .collect::<Vec<_>>()
            .join(",");
        let data_bytes = elements * 4;
        let header = format!(
            r#"{{"__metadata__":{{{metadata}}},"w":{{"dtype":"F32","shape":[{elements}],"data_offsets":[0,{data_bytes}]}}}}"#
        );
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.resize(bytes.len() + data_bytes, 0);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    fn add_component(
        spec: LoadSpec,
        root: &Path,
        component: LtxComponent,
        name: &str,
        config_key: &str,
        config: &str,
        elements: usize,
    ) -> LoadSpec {
        let path = root.join(name);
        write_safetensors(
            &path,
            &[("model_version", "2.5.0"), (config_key, config)],
            elements,
        );
        spec.with_component(component.id(), WeightsSource::File(path))
    }

    fn physical_spec(root: &Path, diffusion_vae: bool, with_encoder: bool) -> LoadSpec {
        let mut load = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()))
            .with_resolved_route(LTX_2_5_DISTILLED_MODEL_ID)
            .with_quant(Quant::Q4);
        load = add_component(
            load,
            root,
            LtxComponent::Transformer,
            "transformer.safetensors",
            "config",
            r#"{"transformer":{"_class_name":"AVTransformer3DModel"}}"#,
            11,
        );
        write_safetensors(&root.join("connector.safetensors"), &[], 43);
        load = add_component(
            load,
            root,
            LtxComponent::TextEncoder,
            "text_encoder.safetensors",
            "gemma_config",
            r#"{"model_type":"gemma4_unified","gemma_version":"gemma4-12b-ltx-v1"}"#,
            13,
        );
        load = add_component(
            load,
            root,
            if diffusion_vae {
                LtxComponent::DiffusionVideoVae
            } else {
                LtxComponent::ConvVideoVae
            },
            if diffusion_vae {
                "diffusion_vae_decoder.safetensors"
            } else {
                "vae_decoder.safetensors"
            },
            "config",
            if diffusion_vae {
                r#"{"vae":{"_class_name":"CausalDiffusionVAE"}}"#
            } else {
                r#"{"vae":{"_class_name":"CausalVideoAutoencoder"}}"#
            },
            17,
        );
        load = add_component(
            load,
            root,
            LtxComponent::AudioVae,
            "audio_vae.safetensors",
            "config",
            r#"{"audio_vae":{},"vocoder":{}}"#,
            19,
        );
        load = add_component(
            load,
            root,
            LtxComponent::DurationHead,
            "duration.safetensors",
            "config",
            r#"{"duration_head":{},"transformer":{}}"#,
            23,
        );
        load = add_component(
            load,
            root,
            LtxComponent::SpatialUpsampler,
            "spatial.safetensors",
            "config",
            r#"{"_class_name":"LatentUpsampler","spatial_upsample":true,"temporal_upsample":false}"#,
            29,
        );
        load = add_component(
            load,
            root,
            LtxComponent::TemporalUpsampler,
            "temporal.safetensors",
            "config",
            r#"{"_class_name":"LatentUpsampler","spatial_upsample":false,"temporal_upsample":true}"#,
            31,
        );
        if with_encoder {
            write_safetensors(&root.join("vae_encoder.safetensors"), &[], 37);
        }
        load
    }

    fn write_tier_manifest(root: &Path, tier: &str, quantized: bool, bits: usize) {
        std::fs::create_dir_all(root).unwrap();
        std::fs::write(
            root.join(crate::tier::TIER_MANIFEST_FILE),
            serde_json::json!({
                "tier": tier,
                "model_version": "2.5.0",
                "quantized": quantized,
                "quantization_bits": bits,
                "quantization_group_size": 64,
                "component_detail": []
            })
            .to_string(),
        )
        .unwrap();
    }

    fn spec(policy: OffloadPolicy, shape: LoadShape) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir("/nonexistent-ltx-2-5".into()))
            .with_resolved_route(LTX_2_5_DISTILLED_MODEL_ID)
            .with_quant(Quant::Q4)
            .with_offload_policy(policy)
            .with_load_shape(shape)
    }

    fn support(
        contract: &MemoryProviderContract,
        strategy: MemoryStrategy,
    ) -> MemoryStrategySupport {
        contract
            .capability(strategy)
            .expect("all rungs declared")
            .support
            .clone()
    }

    /// Rewrite the bundle's transformer component with an explicit `config.transformer` section,
    /// so the test can prove the axes are *read* rather than asserted from the model id.
    fn write_transformer_config(root: &Path, section: &str) {
        write_safetensors(
            &root.join("transformer.safetensors"),
            &[
                ("model_version", "2.5.0"),
                ("config", &format!(r#"{{"transformer":{section}}}"#)),
            ],
            11,
        );
    }

    /// AC (epic SC-22657, E2): the LTX-2.5 contract publishes the architecture axes its loader reads
    /// out of the transformer component's own config section, and the weights-free surface publishes
    /// none of them.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let load = physical_spec(root, false, true);
        write_transformer_config(
            root,
            r#"{"_class_name":"AVTransformer3DModel","num_attention_heads":32,
                "attention_head_dim":128,"num_layers":48}"#,
        );
        let bundle = crate::bundle::resolve_split_bundle(&load).unwrap();
        let contract = crate::route_ltx_2_5()
            .derive_memory_contract_with_overrides(
                &load,
                RouteMemoryDerivationMode::Production,
                RouteMemoryRuntimeFacts {
                    architecture_facts_override: Some(architecture_facts(&load, Some(&bundle))),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // Read from `config.transformer`'s own `num_attention_heads` / `attention_head_dim`
                // / `num_layers` through `AvConfig::from_bundle`.
                attention_heads: Some(32),
                head_dim: Some(128),
                transformer_blocks: Some(48),
                // Structurally absent: LTX patchifies inside the causal video autoencoder, not in
                // the DiT — `patchify_proj` is a per-token Linear(128 -> 4096) over the already
                // flattened `[B, S, 128]` latent, so the denoiser applies no spatial patch factor.
                patch_size: None,
                // `config::LATENT_CHANNELS`.
                latent_channels: Some(128),
                // `config::SPATIAL_SCALE` / `config::TEMPORAL_SCALE`.
                vae_spatial_scale: Some(32),
                vae_temporal_scale: Some(8),
                // `lib.rs: DIT_DTYPE = DType::BF16`.
                activation_dtype_width: Some(2),
                attention_score_budget_elements: None,
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The facts are read, not asserted: a checkpoint declaring a different depth publishes what
        // it actually says.
        write_transformer_config(
            root,
            r#"{"_class_name":"AVTransformer3DModel","num_attention_heads":16,
                "attention_head_dim":64,"num_layers":24}"#,
        );
        let bundle = crate::bundle::resolve_split_bundle(&load).unwrap();
        let mutated = architecture_facts(&load, Some(&bundle));
        assert_eq!(mutated.attention_heads, Some(16));
        assert_eq!(mutated.head_dim, Some(64));
        assert_eq!(mutated.transformer_blocks, Some(24));

        // The registry fixture resolves no bundle and names a weights path that is not on disk.
        let weights_free = weights_free_contract(&spec(
            OffloadPolicy::Resident,
            LoadShape::EagerMaterialization,
        ))
        .unwrap();
        assert!(weights_free.architecture_facts.is_empty());
    }

    /// AC (epic SC-22657, E2): a bundle whose transformer config the LOADER REFUSES publishes no
    /// trunk axis. `lib.rs` does `AvConfig::from_bundle(&bundle)?`, so this checkpoint never builds
    /// a DiT at all — publishing the `ltx_2_5` preset here would be a geometry fact about a load
    /// that cannot happen (and not even the value the loader's `ltx_2_3` per-key base would give).
    #[test]
    fn a_bundle_the_loader_refuses_publishes_no_trunk_axis() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let load = physical_spec(root, false, true);
        // All four `CAPTION_V2_EXPECTED_CONFIG` keys declared, one with the wrong value: upstream's
        // strict rule (`gen_core_ltx::ltx_checkpoint::caption_feature_version`) rejects it, so
        // `AvConfig::from_bundle` — and therefore the loader — errors on this exact bundle. The
        // trunk keys are present and healthy, to prove the `None`s come from the refusal rather
        // than from a missing section.
        write_transformer_config(
            root,
            r#"{"_class_name":"AVTransformer3DModel","num_attention_heads":32,
                "attention_head_dim":128,"num_layers":48,
                "caption_proj_before_connector":false,
                "caption_projection_first_linear":false,
                "caption_proj_input_norm":false,
                "caption_projection_second_linear":false}"#,
        );
        let bundle = crate::bundle::resolve_split_bundle(&load).unwrap();
        assert!(
            crate::config::AvConfig::from_bundle(&bundle).is_err(),
            "fixture must be a bundle the loader itself refuses"
        );

        let facts = architecture_facts(&load, Some(&bundle));
        assert_eq!(facts.attention_heads, None);
        assert_eq!(facts.head_dim, None);
        assert_eq!(facts.transformer_blocks, None);
        // Specifically not the 2.5 preset this used to publish.
        let preset = crate::config::AvConfig::ltx_2_5().video;
        assert_ne!(facts.attention_heads, Some(preset.num_heads as u32));
        assert_ne!(facts.head_dim, Some(preset.head_dim as u32));
        assert_ne!(facts.transformer_blocks, Some(preset.num_layers as u32));
        // The axes that do NOT come from the transformer config are unaffected: crate constants and
        // the DiT dtype, knowable without parsing anything.
        assert_eq!(facts.latent_channels, Some(128));
        assert_eq!(facts.vae_spatial_scale, Some(32));
        assert_eq!(facts.vae_temporal_scale, Some(8));
        assert_eq!(facts.activation_dtype_width, Some(2));

        let contract = crate::route_ltx_2_5()
            .derive_memory_contract_with_overrides(
                &load,
                RouteMemoryDerivationMode::Production,
                RouteMemoryRuntimeFacts {
                    architecture_facts_override: Some(facts),
                    ..Default::default()
                },
            )
            .unwrap();
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);
    }

    #[test]
    fn registration_and_weights_free_surfaces_name_the_distilled_two_five_engine() {
        assert_eq!(
            LTX_2_5_DISTILLED_MEMORY_REGISTRATION.provider_id,
            LTX_2_5_DISTILLED_MODEL_ID
        );
        assert!(crate::route_ltx_2_5().structure.memory_contract.is_some());
        assert_eq!(
            ltx_2_5_distilled_memory_execution().provider_id,
            LTX_2_5_DISTILLED_MODEL_ID
        );
        assert_ne!(
            LTX_2_5_DISTILLED_MEMORY_REGISTRATION.provider_id,
            crate::MODEL_ID
        );
        let surfaces = crate::route_ltx_2_5()
            .memory_contract_surface_specs()
            .unwrap();
        let mut tiers: Vec<_> = surfaces
            .iter()
            .map(|surface| surface.selector.tier)
            .collect();
        tiers.sort();
        tiers.dedup();
        assert_eq!(
            tiers,
            vec![
                gen_core::MemoryContractSurfaceTier::Bf16,
                gen_core::MemoryContractSurfaceTier::Q4,
                gen_core::MemoryContractSurfaceTier::Q8,
            ],
            "every released tier, and only released tiers, carries a weights-free surface"
        );
        assert_eq!(
            surfaces.len(),
            12,
            "3 tiers x resident/sequential x eager/deferred"
        );
        // sc-18791: the shipped q8 tier is a first-class Candle route, so its four rungs must be
        // present rather than filtered out of the weights-free surface.
        let q8: Vec<_> = surfaces
            .iter()
            .filter(|surface| surface.selector.tier == gen_core::MemoryContractSurfaceTier::Q8)
            .collect();
        assert_eq!(q8.len(), 4, "q8 x resident/sequential x eager/deferred");
        for surface in &q8 {
            // Advertising the rung is not reaching it: each q8 surface must build its contract and
            // resolve to the q8 numeric tier the registered safety check re-derives.
            weights_free_contract(&surface.spec)
                .expect("every advertised q8 surface builds its weights-free contract");
            assert_eq!(
                resolved_numeric_tier(&surface.spec).unwrap().quant,
                Some(Quant::Q8)
            );
        }
    }

    /// sc-27307: registry admission and `prepare_execution` decide a production contract the same
    /// way.
    #[test]
    fn registered_prepare_execution_admits_the_production_contract_registry_safety_admits() {
        let directory = tempfile::tempdir().unwrap();
        let load = physical_spec(directory.path(), false, true);
        let contract = memory_strategy_contract(&load).unwrap();
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            resolved_numeric_tier(&load).unwrap(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("text_to_video".into()),
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        assert_eq!(
            registered_safety_check(&load, &contract, &context),
            MemorySafetyDecision::Accept
        );
        assert!(registered_prepare_execution(&load, &contract, &context)
            .unwrap()
            .is_some());
        let mut crossed = contract.clone();
        crossed.provider_id.push_str("-mutated");
        assert!(matches!(
            registered_safety_check(&load, &crossed, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        assert!(registered_prepare_execution(&load, &crossed, &context).is_err());
    }

    #[test]
    fn production_contract_binds_physical_component_and_adapter_residency() {
        let directory = tempfile::tempdir().unwrap();
        let mut load = physical_spec(directory.path(), false, true);
        let adapter = directory.path().join("adapter.safetensors");
        write_safetensors(&adapter, &[], 41);
        load.adapters
            .push(AdapterSpec::new(adapter, 0.75, AdapterKind::Lora));

        let contract = memory_strategy_contract(&load).unwrap();
        assert_eq!(contract.asset_facts.conditioning_bytes, 26 + 86 + 148 + 92);
        assert_eq!(contract.asset_facts.transformer_bytes, 22 + 116 + 124);
        assert_eq!(contract.asset_facts.decoder_bytes, 68 + 76);
        assert_eq!(contract.asset_facts.base_bytes, 352 + 262 + 144);
        assert_eq!(contract.asset_facts.overlay_bytes, 164);
        assert_eq!(
            weights_free_contract(&load).unwrap().asset_facts,
            MemoryAssetFacts::default()
        );

        let overlay = gen_core::adapter_stack_identity(&load.adapters).unwrap();
        let context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedAttention,
            resolved_numeric_tier(&load).unwrap(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("text_to_video".into()),
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: Some(overlay.clone()),
            },
        )
        .unwrap();
        assert_eq!(
            safety_check(
                &contract,
                resolved_numeric_tier(&load).unwrap(),
                Some(&overlay),
                &context,
            ),
            MemorySafetyDecision::Accept
        );
        assert_eq!(
            registered_safety_check(&load, &contract, &context),
            MemorySafetyDecision::Accept
        );
        let mut wrong_overlay = context;
        wrong_overlay.overlay = Some("adapters:wrong".into());
        assert!(matches!(
            safety_check(
                &contract,
                resolved_numeric_tier(&load).unwrap(),
                Some(&overlay),
                &wrong_overlay,
            ),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn dev_adapter_is_a_typed_resident_component_for_every_tier_and_decoder() {
        for (tier, bits, quant) in [
            ("bf16", 16, None),
            ("q4", 4, Some(Quant::Q4)),
            ("q8", 8, Some(Quant::Q8)),
        ] {
            for diffusion_vae in [false, true] {
                let directory = tempfile::tempdir().unwrap();
                let root = directory.path();
                let mut load = physical_spec(root, diffusion_vae, true);
                load.quantize = quant;
                write_tier_manifest(root, tier, quant.is_some(), bits);
                write_safetensors(&root.join("vocoder.safetensors"), &[], 47);
                let adapter = root.join("refinement.safetensors");
                write_safetensors(&adapter, &[], 41);

                let clean = memory_strategy_contract(&load).unwrap();
                assert_eq!(clean.asset_facts.overlay_bytes, 0);
                assert!(clean.resident_components().is_empty());
                load.adapters
                    .push(AdapterSpec::new(adapter, 1.0, AdapterKind::Lora));
                let overlay = gen_core::adapter_stack_identity(&load.adapters).unwrap();

                for (policy, strategy) in [
                    (OffloadPolicy::Resident, MemoryStrategy::Resident),
                    (OffloadPolicy::Sequential, MemoryStrategy::BoundedAttention),
                ] {
                    load.offload_policy = policy;
                    let contract = memory_strategy_contract(&load).unwrap();
                    assert_eq!(
                        contract.asset_facts.base_bytes,
                        clean.asset_facts.base_bytes
                    );
                    assert_eq!(contract.asset_facts.overlay_bytes, 164);
                    assert_eq!(
                        contract.resident_components(),
                        &[MemoryResidentComponent {
                            id: "adapter_stack".to_owned(),
                            kind: MemoryComponentKind::AdapterStack,
                            resident_bytes: 164,
                            bounded_by: None,
                            residency: MemoryComponentResidency::WholeRender,
                        }]
                    );
                    assert_eq!(
                        contract.total_resident_bytes(),
                        clean.asset_facts.base_bytes + 164
                    );
                    let mut context = gen_core::standard_memory_behavior_context(
                        &contract,
                        strategy,
                        resolved_numeric_tier(&load).unwrap(),
                        MemoryBehaviorRoute {
                            mode: MemoryMode::Other("text_to_video".into()),
                            reference_count: 0,
                            use_pid: false,
                            has_phases: false,
                            overlay: Some(overlay.clone()),
                        },
                    )
                    .unwrap();
                    if strategy == MemoryStrategy::BoundedAttention {
                        context.selection.parameters.stage_residency = Some(true);
                        context.selection.parameters.attention_chunk_size = Some(16_777_216);
                        if !diffusion_vae {
                            context.selection.parameters.decode_tile_edge = Some(192);
                            context.selection.parameters.decode_overlap = Some(64);
                        }
                    }
                    assert_eq!(
                        registered_safety_check(&load, &contract, &context),
                        MemorySafetyDecision::Accept
                    );
                    context.overlay = Some("adapters:crossed".into());
                    assert!(matches!(
                        registered_safety_check(&load, &contract, &context),
                        MemorySafetyDecision::Reject { .. }
                    ));
                }
            }
        }
    }

    #[test]
    fn split_routes_expose_the_same_base_weights_for_preload_admission() {
        let root = tempfile::tempdir().unwrap();
        for diffusion_vae in [false, true] {
            let selected = root
                .path()
                .join(if diffusion_vae { "diffusion" } else { "conv" });
            let mut load = physical_spec(&selected, diffusion_vae, true);
            write_tier_manifest(&selected, "q4", true, 4);
            let vocoder = selected.join("vocoder.safetensors");
            write_safetensors(&vocoder, &[], 47);
            let adapter = selected.join("adapter.safetensors");
            write_safetensors(&adapter, &[], 41);
            load.adapters
                .push(AdapterSpec::new(adapter, 1.0, AdapterKind::Lora));

            let bundle = crate::bundle::resolve_split_bundle(&load).unwrap();
            let facts = exact_load_receipt(&load, &bundle).unwrap();
            let mut route = crate::route_ltx_2_5();
            route.bindings.memory = Default::default();
            let registry = gen_core::ProviderRegistryBuilder::new()
                .register_route(route)
                .build()
                .unwrap();
            let footprint = registry
                .footprint(LTX_2_5_DISTILLED_MODEL_ID, &load)
                .unwrap()
                .expect("the LTX-2.5 route must publish a preload footprint");
            assert_eq!(footprint.text_encoder, 26);
            assert_eq!(footprint.vae, 68 + 76 + 188);
            assert_eq!(
                footprint.text_encoder + footprint.dit + footprint.vae,
                facts.base_bytes,
                "the preload footprint must account for the complete base with no adapter bytes"
            );
            assert_eq!(facts.overlay_bytes, 164);
            std::fs::remove_file(vocoder).unwrap();
            assert!(registry
                .footprint(LTX_2_5_DISTILLED_MODEL_ID, &load)
                .unwrap_err()
                .to_string()
                .contains("vocoder"));
        }
    }

    /// Feature-end review (SC-22667, E1). A converted 2.5 tier splits the vocoder out into its own
    /// `vocoder.safetensors` beside the audio VAE — `lib.rs` refuses to load a converted tier
    /// without it and opens it at `VAE_DTYPE` — while the bundle layout keeps both the `audio_vae`
    /// and `vocoder` config sections inside one file. Charging `LtxComponent::AudioVae` alone was
    /// therefore correct for a bundle and left the whole vocoder resident and unpriced on every
    /// converted tier.
    ///
    /// Mutation that fails this: dropping the `optional_component_bytes(&vocoder_path, …)` term, so
    /// the sibling file reads as 0 and the decoder stays at the bundle figure.
    ///
    /// The gate is the loader's own converted-tier predicate, `Ltx25Tier::detect(root)`, not the
    /// sibling file's presence (SC-22667 review): a bundle with a stray `vocoder.safetensors` is
    /// not charged for a vocoder it never opens, and a converted tier missing the sibling errors
    /// the way `lib.rs` errors, rather than pricing 0 for a load that will refuse. Mutations that
    /// fail those two: gating on `vocoder_path.exists()` (the stray-sibling bundle prices 47 * 4 and
    /// the missing-sibling tier prices 0 instead of erroring).
    #[test]
    fn a_converted_tiers_sibling_vocoder_is_charged_to_the_decoder() {
        let directory = tempfile::tempdir().unwrap();
        let load = physical_spec(directory.path(), false, true);

        // The bundle shape: the vocoder lives inside `audio_vae.safetensors`, with no sibling.
        let bundle = memory_strategy_contract(&load).unwrap();
        assert_eq!(bundle.asset_facts.decoder_bytes, 68 + 76);

        // A stray sibling on a bundle (no converted-tier manifest) is not what the loader opens.
        write_safetensors(&directory.path().join("vocoder.safetensors"), &[], 47);
        assert_eq!(
            memory_strategy_contract(&load)
                .unwrap()
                .asset_facts
                .decoder_bytes,
            68 + 76,
            "a bundle never opens a sibling vocoder file"
        );

        // The converted shape: the tier manifest the loader branches on, plus the split-out vocoder
        // the loader then requires. `physical_spec` selects Q4, so the manifest declares q4.
        write_tier_manifest(directory.path(), "q4", true, 4);
        let converted = memory_strategy_contract(&load).unwrap();
        assert_eq!(
            converted.asset_facts.decoder_bytes,
            68 + 76 + 47 * 4,
            "the sibling vocoder is resident and must be charged"
        );

        // A converted tier WITHOUT the sibling is a load `lib.rs` refuses; the receipt refuses too.
        std::fs::remove_file(directory.path().join("vocoder.safetensors")).unwrap();
        let missing = memory_strategy_contract(&load)
            .expect_err("a converted tier missing vocoder.safetensors must not price")
            .to_string();
        assert!(missing.contains("vocoder"), "unexpected: {missing}");
        write_safetensors(&directory.path().join("vocoder.safetensors"), &[], 47);
        // Nothing else moves, and `base_bytes` stays its own decomposition.
        assert_eq!(
            converted.asset_facts.conditioning_bytes,
            bundle.asset_facts.conditioning_bytes
        );
        assert_eq!(
            converted.asset_facts.transformer_bytes,
            bundle.asset_facts.transformer_bytes
        );
        assert_eq!(
            converted.asset_facts.base_bytes,
            bundle.asset_facts.base_bytes + 47 * 4
        );
        gen_core_testkit::check_memory_contract_asset_facts(&converted)
            .unwrap_or_else(|errors| panic!("{errors:?}"));
    }

    #[test]
    fn physical_tier_manifest_must_match_the_requested_dense_or_q4_selector() {
        let directory = tempfile::tempdir().unwrap();
        write_tier_manifest(directory.path(), "q4", true, 4);
        let q4 =
            LoadSpec::new(WeightsSource::Dir(directory.path().to_path_buf())).with_quant(Quant::Q4);
        assert_eq!(resolved_numeric_tier(&q4).unwrap().quant, Some(Quant::Q4));
        assert!(resolved_numeric_tier(&LoadSpec::new(WeightsSource::Dir(
            directory.path().to_path_buf()
        )))
        .is_err());

        write_tier_manifest(directory.path(), "bf16", false, 16);
        let dense = LoadSpec::new(WeightsSource::Dir(directory.path().to_path_buf()));
        assert_eq!(resolved_numeric_tier(&dense).unwrap().quant, None);
        assert!(resolved_numeric_tier(&q4).is_err());
    }

    #[test]
    fn diffusion_vae_contract_does_not_require_a_convolutional_decoder() {
        let directory = tempfile::tempdir().unwrap();
        let load = physical_spec(directory.path(), true, false);
        assert!(!load
            .components
            .contains_key(LtxComponent::ConvVideoVae.id()));
        let contract = memory_strategy_contract(&load).unwrap();
        assert_eq!(contract.asset_facts.conditioning_bytes, 26 + 86 + 92);
        assert_eq!(contract.asset_facts.decoder_bytes, 68 + 76);
        assert_eq!(
            support(&contract, MemoryStrategy::BoundedDecode),
            MemoryStrategySupport::Missing
        );
    }

    #[test]
    fn sequential_deferred_selects_windowing_but_resident_or_eager_does_not() {
        let sequential = weights_free_contract(&spec(
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
        ))
        .unwrap();
        assert_eq!(
            support(&sequential, MemoryStrategy::BoundedTransformerResidency),
            MemoryStrategySupport::Implemented
        );
        assert!(sequential.lifecycle.transformer_window_materialization);

        for unavailable in [
            spec(OffloadPolicy::Resident, LoadShape::DeferredMaterialization),
            spec(OffloadPolicy::Sequential, LoadShape::EagerMaterialization),
        ] {
            let contract = weights_free_contract(&unavailable).unwrap();
            assert_eq!(
                support(&contract, MemoryStrategy::BoundedTransformerResidency),
                MemoryStrategySupport::Missing
            );
            assert!(!contract.lifecycle.transformer_window_materialization);
        }
    }

    #[test]
    fn bounded_decode_is_exactly_the_convolutional_route() {
        let conv = spec(OffloadPolicy::Resident, LoadShape::EagerMaterialization);
        let conv_contract = weights_free_contract(&conv).unwrap();
        assert_eq!(
            support(&conv_contract, MemoryStrategy::BoundedDecode),
            MemoryStrategySupport::Implemented
        );
        assert!(conv_contract.lifecycle.decode_tiling);
        assert_eq!(
            conv_contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            DECODE_TILE_EDGES
        );

        let diff = conv.with_component(
            LtxComponent::DiffusionVideoVae.id(),
            WeightsSource::File("/nonexistent/diffvae.safetensors".into()),
        );
        let diff_contract = weights_free_contract(&diff).unwrap();
        assert_eq!(
            support(&diff_contract, MemoryStrategy::BoundedDecode),
            MemoryStrategySupport::Missing
        );
        assert!(!diff_contract.lifecycle.decode_tiling);
        assert!(diff_contract
            .capability(MemoryStrategy::BoundedDecode)
            .unwrap()
            .parameters
            .decode_tile_edges
            .is_empty());
    }

    #[test]
    fn shared_scope_threads_attention_and_window_into_request_memory() {
        let load = spec(
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
        );
        let contract = weights_free_contract(&load).unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
            resolved_numeric_tier(&load).unwrap(),
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("text_to_video".into()),
                reference_count: 0,
                use_pid: false,
                has_phases: false,
                overlay: None,
            },
        )
        .unwrap();
        context.geometry.width = 512;
        context.geometry.height = 512;
        context.geometry.frames = 17;
        let mut handle = prepare_execution(
            &contract,
            resolved_numeric_tier(&load).unwrap(),
            None,
            Device::Cpu,
            &context,
        )
        .unwrap()
        .unwrap();
        let mut request = GenerationRequest {
            prompt: "scope".into(),
            width: 512,
            height: 512,
            frames: Some(17),
            ..Default::default()
        };
        handle.apply_to_request(&mut request).unwrap();
        let execution = transformer_execution(&request, Some(&contract), false).unwrap();
        assert_eq!(
            execution.attention_chunk_size,
            context.selection.parameters.attention_chunk_size
        );
        assert_eq!(
            execution.transformer_window_size,
            context.selection.parameters.transformer_window_size
        );
        assert!(execution.is_streamed());
    }

    #[test]
    fn direct_requests_cannot_smuggle_unpublished_transformer_or_decode_controls() {
        let load = spec(
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
        );
        let contract = weights_free_contract(&load).unwrap();
        let mut request = GenerationRequest {
            memory: Some(gen_core::GenerationMemory {
                chunk_attention: true,
                attention_chunk_size: Some(123),
                ..Default::default()
            }),
            ..Default::default()
        };
        assert!(transformer_execution(&request, Some(&contract), false).is_err());

        request.memory = Some(gen_core::GenerationMemory {
            stream_transformer_blocks: true,
            transformer_window_size: Some(1),
            transformer_window_component: Some(TransformerComponent::TextEncoder),
            ..Default::default()
        });
        assert!(transformer_execution(&request, Some(&contract), false).is_err());

        request.memory = Some(gen_core::GenerationMemory {
            tile_vae_decode: true,
            decode_tile_edge: Some(DECODE_TILE_EDGES[0]),
            decode_overlap: Some(DECODE_OVERLAP),
            ..Default::default()
        });
        assert!(transformer_execution(&request, Some(&contract), true).is_err());
        assert!(selected_decode_cap(&request, true).is_err());
    }

    #[test]
    fn registered_safety_is_contract_and_tier_exact() {
        let load = spec(
            OffloadPolicy::Sequential,
            LoadShape::DeferredMaterialization,
        );
        let contract = weights_free_contract(&load).unwrap();
        let fixtures = registered_valid_fixtures(
            &load,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap();
        let context = &fixtures[0].context;
        assert_eq!(
            safety_check(
                &contract,
                resolved_numeric_tier(&load).unwrap(),
                None,
                context,
            ),
            MemorySafetyDecision::Accept
        );
        assert_eq!(
            registered_safety_check(&load, &contract, context),
            MemorySafetyDecision::Accept
        );
        let mut wrong_tier = context.clone();
        wrong_tier.selection.tier.quant = None;
        assert!(matches!(
            safety_check(
                &contract,
                resolved_numeric_tier(&load).unwrap(),
                None,
                &wrong_tier,
            ),
            MemorySafetyDecision::Reject { .. }
        ));
        let mut wrong_contract = contract.clone();
        wrong_contract.provider_id.push_str("-mutated");
        assert!(matches!(
            registered_safety_check(&load, &wrong_contract, context),
            MemorySafetyDecision::Reject { .. }
        ));
        assert!(registered_prepare_execution(&load, &wrong_contract, context).is_err());
    }

    #[test]
    fn every_declared_surface_conforms_and_behavior_is_executable() {
        for surface in crate::route_ltx_2_5()
            .derive_memory_contract_surfaces()
            .unwrap()
        {
            gen_core_testkit::check_memory_strategy_contract(&surface.contract).unwrap();
        }
        let mut r23 = crate::route_ltx_2_3();
        r23.bindings.memory = Default::default();
        let mut r25 = crate::route_ltx_2_5();
        r25.bindings.memory = Default::default();
        let registry = crate::register_memory_contract_surfaces(
            gen_core::ProviderRegistryBuilder::new()
                .register_route(r23)
                .register_route(r25),
        )
        .build()
        .unwrap();
        gen_core_testkit::memory_contract_surface_registry_conformance(&registry);
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        gen_core_testkit::memory_strategy_registry_conformance(&registry, &generic);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &generic);
    }

    #[test]
    fn published_parameters_are_non_degenerate() {
        for pair in TRANSFORMER_WINDOW_SIZES.windows(2) {
            assert_eq!(pair[1], pair[0] * 2);
        }
        for &window in TRANSFORMER_WINDOW_SIZES {
            let plan = gen_core::block_window::BlockPlan::new(48, window as usize).unwrap();
            assert!(plan.is_bounded());
            assert_eq!(plan.window_count(), 48 / window as usize);
        }
        assert!(ATTENTION_CHUNK_SIZES
            .windows(2)
            .all(|pair| pair[0] > pair[1]));
    }
}
