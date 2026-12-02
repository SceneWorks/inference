//! Candle/CUDA FLUX.1 adoption of the shared image-memory ladder (SC-15823).
//!
//! Both `flux1_schnell` and `flux1_dev` execute this one contract. Rung 1 is the existing
//! CLIP/T5 -> denoise/decode residency split, rung 2 bounds the VAE decode, rung 3 uses the shared
//! attention planner, and rung 4 windows the 19 double plus 38 single FLUX transformer blocks.

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadSpec, MemoryAssetFacts, MemoryCalibrationIdentity,
    MemoryComponentKind, MemoryComponentResidency, MemoryFormulaVariable, MemoryMode,
    MemoryNumericTier, MemoryPrerequisiteScope, MemoryProfileGates, MemoryProfileTier,
    MemoryProviderContract, MemoryRequestScope, MemoryResidentComponent, MemoryRunContext,
    MemorySafetyDecision, MemoryStrategy, PerComponentBytes, Precision, ProviderMemoryProfile,
    Quant, ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteCudaCapabilityMode, RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryDerivationMode, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RoutePrerequisiteEdge, RoutePrerequisiteEmission, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy, RouteWindowSequentialOffload,
    TransformerComponent, WeightsSource,
};
#[cfg(test)]
use candle_gen::gen_core::{
    GenerationMemory, LoadShape, MemoryGeometry, MemoryPhase, MemoryRunOutcome,
    MemoryStrategySupport,
};

pub const DECODE_TILE_EDGE: u32 = 512;
// The tuple bounds row-wise latent transfer into a whole-frame CPU decode. It is deliberately not a
// family of independently decoded spatial VAE tiles: FLUX GroupNorm makes that numerically unsafe.
pub const DECODE_TILE_EDGES: &[u32] = &[DECODE_TILE_EDGE];
pub const DECODE_OVERLAP: u32 = 128;
pub const ATTENTION_CHUNK_SIZE: u32 =
    gen_core::attention_budget::CONSTRAINED_ATTN_SCORES_BUDGET as u32;
pub const TRANSFORMER_WINDOW_SIZES: &[u32] = &[1];
pub const DEFAULT_TRANSFORMER_WINDOW: usize = 1;
pub const TRANSFORMER_BLOCKS: u32 = 57;
pub const CALIBRATION_FINGERPRINT: &str =
    "flux1-cuda-staged-tiled-decode-bounded-attention-device-format-blocks-v1";

/// The XLabs reference route is the public character-image path plus the ordinary text route.
/// Keep the admitted mode identity intact for evidence and scope keying.
pub(crate) fn accepts_ip_public_mode(mode: &MemoryMode) -> bool {
    matches!(mode, MemoryMode::TextToImage)
        || matches!(mode, MemoryMode::Other(name) if name == "character_image")
}

/// Strict ControlNet also serves public style variations over a pose/canny/depth control source.
pub(crate) fn accepts_control_public_mode(mode: &MemoryMode) -> bool {
    accepts_ip_public_mode(mode)
        || matches!(mode, MemoryMode::Other(name) if name == "style_variations")
}

const FLUX_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const FLUX_CHUNK_SIZES: &[u32] = &[ATTENTION_CHUNK_SIZE];
const FLUX_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];
const FLUX_PREREQUISITES: &[RoutePrerequisiteEdge] = &[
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
const FLUX_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::OverlayBytes,
    MemoryFormulaVariable::DecodeTileArea,
    MemoryFormulaVariable::AttentionChunkSize,
    MemoryFormulaVariable::TransformerWindowSize,
];

pub fn reference_backbone_contract_spec(
    surface_universe: RouteMemorySurfaceUniverse,
    calibration_fingerprint: &'static str,
    overlay_policy: RouteWindowOverlayPolicy,
    require_streamable_weight_plan: bool,
) -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Always,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: FLUX_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: FLUX_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: TRANSFORMER_WINDOW_SIZES,
            components: FLUX_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan,
            overlay_policy,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: FLUX_PREREQUISITES,
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::AlwaysComponentPhaseEnvelope,
            base_variables: FLUX_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(calibration_fingerprint),
            production_default: RouteCalibrationSource::Fixed(calibration_fingerprint),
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

pub(crate) fn flux_memory_contract_spec() -> RouteMemoryContractSpec {
    reference_backbone_contract_spec(
        RouteMemorySurfaceUniverse::StandardCandle,
        CALIBRATION_FINGERPRINT,
        RouteWindowOverlayPolicy::AllowSingleControlOrIpNoAdapters,
        true,
    )
}

pub fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::standard_architecture_facts(&MEMORY_PROFILE, provider_id, spec)
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let variant = crate::Variant::from_model_id(provider_id).unwrap_or(crate::Variant::Dev);
    let components = loaded_component_bytes(spec, variant)?;
    let overlays = overlay_components(spec);
    let overlay_bytes = overlays
        .iter()
        .map(|component| component.resident_bytes)
        .sum();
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
        resident_components: overlays,
        replace_resident_components: true,
        include_overlay_variable: None,
        calibration_override: None,
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

fn overlay_components(spec: &LoadSpec) -> Vec<MemoryResidentComponent> {
    let mut components = [
        (
            "flux_control",
            MemoryComponentKind::ControlBranch,
            spec.control.as_ref(),
        ),
        (
            "flux_xlabs_ip",
            MemoryComponentKind::IpAdapter,
            spec.ip_adapter.as_ref(),
        ),
    ]
    .into_iter()
    .filter_map(|(id, kind, source)| {
        let source = source?;
        let path = match source {
            WeightsSource::Dir(path) | WeightsSource::File(path) => path,
        };
        let resident_bytes = gen_core::weightsmeta::safetensors_path_bytes(path);
        (resident_bytes > 0).then(|| MemoryResidentComponent {
            id: id.to_owned(),
            kind,
            resident_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        })
    })
    .collect::<Vec<_>>();
    if let Some(source) = spec.components.get("flux_ip_image_encoder") {
        let path = match source {
            WeightsSource::Dir(path) | WeightsSource::File(path) => path,
        };
        let resident_bytes = gen_core::weightsmeta::safetensors_path_bytes(path);
        if resident_bytes > 0 {
            components.push(MemoryResidentComponent {
                id: "flux_ip_image_encoder".to_owned(),
                kind: MemoryComponentKind::IpAdapter,
                resident_bytes,
                bounded_by: None,
                residency: MemoryComponentResidency::WholeRender,
            });
        }
    }
    components
}

pub(crate) fn provider_contract(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = crate::Variant::from_model_id(provider_id).unwrap_or(crate::Variant::Dev);
    let mut contract = crate::route_base(variant).memory_contract_for_route(spec)?;
    if provider_id != variant.model_id() {
        contract.provider_id = provider_id.to_owned();
        contract.architecture_facts = snapshot_architecture_facts(provider_id, spec);
    }
    Ok(contract)
}

/// Whether the snapshot at `root` loads through the **diffusers component layout**
/// (`transformer/`, `vae/` subdirs) rather than the black-forest-labs single-file layout — the same
/// discrimination `pipeline::FluxPipeline::uses_diffusers_layout` performs before it picks a
/// loader, mirrored here so pricing and loading read the same component paths.
///
/// Best-effort by design: a `transformer/config.json` that is unreadable or malformed reads as
/// "not packed" here, because this seam prices bytes and the loader itself is the one that must
/// fail loudly on a corrupt snapshot.
fn uses_diffusers_layout(root: &std::path::Path, variant: crate::Variant) -> bool {
    let packed = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(root.join("transformer").join("config.json")),
"crates/media/candle-gen/candle-gen-flux/src/memory_strategy.rs::uses_diffusers_layout::std::fs::read_to_string@4995",
ArtifactInput,
root.join("transformer").join("config.json"),
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| candle_gen::quant::PackedConfig::from_config(&value))
        .is_some();
    // The BFL root checkpoint is checked FIRST for the non-packed case so a *full* black-forest-labs
    // snapshot — which ships BOTH the root single-file AND the diffusers subdirs — is priced on the
    // stock path it actually takes.
    packed
        || (!root.join(variant.transformer_file()).is_file() && root.join("transformer").is_dir())
}

/// The exact component paths this spec's loader resolves, priced as the bytes each component's
/// loader leaves **resident** — read from the safetensors headers, never from the file size.
///
/// Both layouts read the text encoders from `text_encoder/` + `text_encoder_2/`, but they differ on
/// the other two components, and naming only the diffusers subdirs published **zero** transformer
/// and decoder bytes for every stock BFL snapshot — the layout `pipeline::load_stock_components`
/// serves, which reads the DiT from the root `flux1-{dev,schnell}.safetensors` and the VAE from the
/// root `ae.safetensors` (epic SC-22657, E1).
///
/// Every dense float tensor lands at [`ACTIVATION_DTYPE`] (`lib.rs` pins `DType::BF16` for every
/// component), whatever width the file ships: the stock BFL `ae.safetensors` is **F32 on disk**
/// (`flux1_load::vae` materializes it at `self.dtype`), so its file size is twice its residency,
/// while the bf16 DiT / T5 / CLIP files price 1:1. An on-disk byte sum therefore over-declared the
/// stock decoder 2x and — worse, E3 — under-declared the packed tiers.
///
/// The packed q4/q8 diffusers tiers ([`snapshot_quant_tier`], sc-9407) ship each projection as an
/// MLX `.weight` U32 / `.scales` / `.biases` triple. `FluxDit` / `PackedT5Encoder` /
/// `PackedClipText` load every triple through `QLinear::linear_detect` / `QEmbedding::detect`,
/// which repack it into one resident GGML `QTensor` — `Q4_1` at 20 B per 32 values (5 bits per
/// element, not the 4.5 the file holds) or `Q8_0` at 34 B — so those are priced through
/// [`candle_gen::quant::mlx_packed_qtensor_resident_bytes`] and the sidecars, transient pack
/// inputs, at nothing. The VAE is the one exception: `pipeline::vae_vb_dequantized` dequantizes its
/// eight packed mid-block attention projections to **dense** bf16 before the stock `AutoEncoderKL`
/// reads them, so a packed VAE triple is priced as the dense `[out, in]` bf16 matrix it becomes.
fn loaded_component_bytes(
    spec: &LoadSpec,
    variant: crate::Variant,
) -> gen_core::Result<PerComponentBytes> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Ok(PerComponentBytes::default());
    };
    const TEXT_ENCODERS: &[&str] = &["text_encoder", "text_encoder_2"];
    let (dit, vae) = if uses_diffusers_layout(root, variant) {
        ("transformer", "vae")
    } else {
        (variant.transformer_file(), "ae.safetensors")
    };
    let sum = |names: &[&str], packed: PackedResidency| -> gen_core::Result<u64> {
        names.iter().try_fold(0_u64, |total, name| {
            total
                .checked_add(resident_component_bytes(&root.join(name), packed)?)
                .ok_or_else(|| gen_core::Error::Msg("flux1: component byte sum overflow".into()))
        })
    };
    Ok(PerComponentBytes {
        text_encoder: sum(TEXT_ENCODERS, PackedResidency::Ggml)?,
        dit: sum(&[dit], PackedResidency::Ggml)?,
        vae: sum(&[vae], PackedResidency::DequantizedDense)?,
    })
}

/// What one loader does with an MLX packed affine triple it finds in a component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PackedResidency {
    /// Repacked into one resident GGML `QTensor` (`QLinear::linear_detect` / `QEmbedding::detect`):
    /// the DiT and both text encoders.
    Ggml,
    /// Dequantized to a dense [`ACTIVATION_DTYPE`] matrix before the stock module reads it
    /// (`pipeline::vae_vb_dequantized`): the VAE.
    DequantizedDense,
}

/// Bytes one float element of any FLUX.1 component occupies once resident: [`ACTIVATION_DTYPE`]'s
/// width, because every `VarBuilder` in `pipeline.rs` / `flux1_load.rs` is built at `self.dtype`.
fn float_width() -> u64 {
    ACTIVATION_DTYPE.size_in_bytes() as u64
}

/// Resident bytes of one component path (a subdir of shards or a flat file). An absent path
/// contributes `0` — the weights-free contract surfaces name a sentinel root that is not on disk,
/// and a partial tree's missing component is the loader's failure to report, not this seam's.
fn resident_component_bytes(
    path: &std::path::Path,
    packed: PackedResidency,
) -> gen_core::Result<u64> {
    use std::collections::{HashMap, HashSet};

    if gen_core::weightsmeta::safetensors_path_bytes(path) == 0 {
        return Ok(0);
    }
    let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
    let encoded = candle_gen::logical_weights::projection_prices(
        path,
        &headers,
        |_| float_width(),
        candle_gen::logical_weights::standard_linear_weight,
    )?;
    let by_name: HashMap<&str, &gen_core::weightsmeta::SafetensorsTensorHeader> = headers
        .iter()
        .map(|header| (header.name.as_str(), header))
        .collect();
    let packed_bases: HashSet<&str> = headers
        .iter()
        .filter_map(|header| header.name.strip_suffix(".scales"))
        .collect();
    headers.iter().try_fold(0_u64, |total, tensor| {
        if tensor
            .name
            .strip_suffix(".scales")
            .or_else(|| tensor.name.strip_suffix(".biases"))
            .is_some_and(|base| packed_bases.contains(base))
        {
            // Sidecars of a packed triple are inputs to the repack / dequant, never resident.
            return Ok(total);
        }
        let packed_base = tensor
            .name
            .strip_suffix(".weight")
            .filter(|base| packed_bases.contains(base));
        let bytes = if let Some(&bytes) = encoded.get(&tensor.name) {
            bytes
        } else if let Some(base) = packed_base {
            let sidecar = |suffix: &str| {
                by_name
                    .get(format!("{base}.{suffix}").as_str())
                    .copied()
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported(format!(
                            "flux1: packed weight {:?} in {} is missing its .{suffix} sidecar",
                            tensor.name,
                            path.display()
                        ))
                    })
            };
            let (scales, biases) = (sidecar("scales")?, sidecar("biases")?);
            match packed {
                PackedResidency::Ggml => candle_gen::quant::mlx_packed_qtensor_resident_bytes(
                    tensor,
                    scales,
                    biases,
                    candle_gen::quant::MLX_GROUP_SIZE,
                )?,
                PackedResidency::DequantizedDense => dequantized_dense_bytes(tensor, scales)?,
            }
        } else if let Some((rows, cols)) = tensor.stored_ggml_block_matrix() {
            // A Candle-native GGML tier's stored blocks (SW-7285): resident as published on the
            // GGML loaders, dequantized to a dense `[rows, cols]` matrix by the VAE.
            match packed {
                PackedResidency::Ggml => tensor.data_bytes,
                PackedResidency::DequantizedDense => u64::try_from(rows)
                    .ok()
                    .zip(u64::try_from(cols).ok())
                    .and_then(|(rows, cols)| rows.checked_mul(cols))
                    .and_then(|elements| elements.checked_mul(float_width()))
                    .ok_or_else(|| {
                        gen_core::Error::Msg(format!(
                            "flux1: dense size overflow for {:?}",
                            tensor.name
                        ))
                    })?,
            }
        } else if tensor.is_float() {
            tensor.materialized_bytes(float_width())?
        } else {
            tensor.data_bytes
        };
        total
            .checked_add(bytes)
            .ok_or_else(|| gen_core::Error::Msg("flux1: resident byte sum overflow".into()))
    })
}

/// Bytes of the dense [`ACTIVATION_DTYPE`] `[out, in]` matrix an MLX packed triple dequantizes to
/// (`candle_gen::quant::dequant_packed_to_dense`): `out` rows from the packed weight, `in` = scale
/// columns x the MLX group size.
fn dequantized_dense_bytes(
    weight: &gen_core::weightsmeta::SafetensorsTensorHeader,
    scales: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    let ([out, _], [_, groups]) = (weight.shape.as_slice(), scales.shape.as_slice()) else {
        return Err(gen_core::Error::Unsupported(format!(
            "flux1: packed VAE triple {:?} must be rank 2 with rank-2 scales",
            weight.name
        )));
    };
    let overflow =
        || gen_core::Error::Msg(format!("flux1: dense size overflow for {:?}", weight.name));
    let input = u64::try_from(*groups)
        .ok()
        .and_then(|groups| groups.checked_mul(candle_gen::quant::MLX_GROUP_SIZE as u64))
        .ok_or_else(overflow)?;
    u64::try_from(*out)
        .ok()
        .and_then(|out| out.checked_mul(input))
        .and_then(|elements| elements.checked_mul(float_width()))
        .ok_or_else(overflow)
}

/// Activation dtype the loaded FLUX.1 pipeline computes in — `lib.rs` / `pipeline.rs` pin
/// `DType::BF16` for the DiT trunk, so this is the provider's real activation width rather than a
/// memory-model literal.
const ACTIVATION_DTYPE: candle_gen::candle_core::DType = candle_gen::candle_core::DType::BF16;

/// Architecture axes for the FLUX.1 reference backbone (epic SC-22657, E2).
///
/// The trunk geometry comes from the same `candle_transformers::models::flux::model::Config` the
/// loader builds the DiT from — and from the *variant that provider id selects*, resolved through
/// [`crate::Variant::from_model_id`] exactly as `candle-gen-flux2` threads its own variant. The two
/// registered variants happen to be dimensionally identical today (`hidden_size 3072` /
/// `num_heads 24` / `depth 19` / `depth_single_blocks 38`, differing only in `guidance_embed`), but
/// pinning the dev preset for both would silently publish dev's geometry for schnell the moment
/// that stopped being true, which is the class of defect these facts exist to remove.
///
/// Heads and head width come from that preset **only** — never from `<root>/transformer/config.json`.
/// `pipeline.rs::dit_block_counts` threads exactly two keys of that file into the trunk
/// (`num_layers` / `num_single_layers`); `num_attention_heads` / `attention_head_dim` are not
/// read at load, so a snapshot declaring them differently still builds the preset's 24 x 128
/// attention. Publishing the file's values (the shape the feature-end review caught) would describe
/// a trunk this crate never constructs.
///
/// `transformer_blocks` is the **total** trunk depth: FLUX stacks the double-stream blocks and then
/// the single-stream blocks in one sequence, and every one of them is a materialization unit for
/// the block-window rung. The two counts are read from `<root>/transformer/config.json`
/// (`num_layers` / `num_single_layers`) exactly as `pipeline.rs::dit_block_counts` does — and, like
/// that function, **only on the diffusers layout that calls it**. The BFL single-file layout builds
/// `FluxDit` straight from the preset, so it publishes the preset's counts even when a full BFL
/// snapshot happens to ship a `transformer/` config alongside its root checkpoint: reading a
/// different source than the loader would publish geometry the built model does not have.
///
/// `patch_size` has no config key on either component, so it is *derived* rather than asserted:
/// FLUX packs 2x2 latent neighbourhoods outside the DiT, which is exactly why the trunk's
/// `in_channels` is 64 = 16 latent channels x 2x2, and
/// [`candle_gen::architecture_facts::patch_size_from_channels`] recovers the packing edge from that
/// pair. `vae_temporal_scale` stays `None` — FLUX.1 ships the image `AutoencoderKL`, which has no
/// temporal axis at all, and a structurally absent axis is declared absent rather than zero (E2).
///
/// A weights-free contract surface names a sentinel path that is deliberately not on disk: no
/// pipeline has been resolved there, so no axis is knowable and every one stays `None` — the guard
/// [`gen_core::standard_architecture_facts`] applies before calling this derivation.
fn architecture_facts_from_snapshot(
    provider_id: &str,
    root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    // The variant this provider id names, not a pinned `Dev`. A bespoke identity route built on
    // this shared backbone (`reference_backbone_contract`) carries its own id and runs the dev
    // trunk, which is what the fallback covers.
    let variant = crate::Variant::from_model_id(provider_id).unwrap_or(crate::Variant::Dev);
    let dit = crate::pipeline::flux_config(variant);
    let vae = crate::vae::native::Config::dev();
    // Read the block counts from `transformer/config.json` only on the layout whose loader reads
    // them. `pipeline::dit_block_counts` is called from `load_diffusers_components` alone; the
    // stock BFL path builds `FluxDit::new(&flux_config(variant), ..)`, whose depth comes from the
    // preset. A *full* BFL snapshot ships both the root single file and the diffusers subdirs, so
    // reading the file unconditionally published a trunk depth the stock loader never builds.
    let transformer_config =
        uses_diffusers_layout(root, variant).then(|| af::component_config(root, "transformer"));
    let transformer_config = transformer_config.flatten();
    let double = af::axis_of(transformer_config.as_ref(), &["num_layers"])
        .or_else(|| af::declared(dit.depth));
    let single = af::axis_of(transformer_config.as_ref(), &["num_single_layers"])
        .or_else(|| af::declared(dit.depth_single_blocks));
    let latent_channels = af::declared(vae.z_channels);
    gen_core::MemoryArchitectureFacts {
        // The preset the loader builds the trunk from; the config file's head keys are not threaded
        // into the model, so they are not read here either.
        attention_heads: af::declared(dit.num_heads),
        // The preset's `hidden_size / num_heads`, published only because that quotient divides
        // evenly.
        head_dim: af::head_dim(af::declared(dit.hidden_size), af::declared(dit.num_heads)),
        transformer_blocks: double.and_then(|double| double.checked_add(single?)),
        // The packing edge the trunk's own input width implies: `in_channels 64 / 16 latent
        // channels = 4`, a 2x2 neighbourhood.
        patch_size: af::patch_size_from_channels(af::declared(dit.in_channels), latent_channels),
        // `vae::native::Config::dev().z_channels`.
        latent_channels,
        // `ch_mult` is four stages, so three halvings: x8.
        vae_spatial_scale: af::declared(vae.ch_mult.len())
            .and_then(|stages| stages.checked_sub(1))
            .and_then(|downsamples| (downsamples <= 5).then(|| 1_u32 << downsamples)),
        // Structurally absent: the FLUX.1 image autoencoder has no frames-per-latent axis.
        vae_temporal_scale: None,
        activation_dtype_width: af::dtype_width(ACTIVATION_DTYPE),
    }
}

/// Build the shared FLUX.1 reference-backbone ladder for a bespoke provider that owns a resident
/// conditioning stack. The caller supplies the exact resident components and a provider-specific
/// calibration identity; this deliberately prevents a bespoke identity route from inheriting base
/// FLUX evidence merely because both routes execute the same 57-block trunk.
pub fn reference_backbone_runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
    resident_components: Vec<MemoryResidentComponent>,
    calibration_fingerprint: &str,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let variant = crate::Variant::from_model_id(provider_id).unwrap_or(crate::Variant::Dev);
    let components = loaded_component_bytes(spec, variant)?;
    let overlay_bytes = resident_components
        .iter()
        .map(|component| component.resident_bytes)
        .sum();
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
        include_overlay_variable: Some(true),
        calibration_override: Some(Some(MemoryCalibrationIdentity::new(
            calibration_fingerprint,
            spec.load_shape,
        ))),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: Some(snapshot_architecture_facts(provider_id, spec)),
        resolved_quant_override: None,
    })
}

pub fn reference_backbone_contract(
    provider_id: &str,
    spec: &LoadSpec,
    resident_components: Vec<MemoryResidentComponent>,
    calibration_fingerprint: &str,
) -> gen_core::Result<MemoryProviderContract> {
    let variant = crate::Variant::from_model_id(provider_id).unwrap_or(crate::Variant::Dev);
    let runtime = reference_backbone_runtime_facts(
        provider_id,
        spec,
        resident_components,
        calibration_fingerprint,
    )?;
    let mut contract = crate::route_base(variant).derive_memory_contract_with_overrides(
        spec,
        RouteMemoryDerivationMode::Production,
        runtime,
    )?;
    contract.provider_id = provider_id.to_owned();
    Ok(contract)
}

pub(crate) fn snapshot_quant_tier(
    spec: &LoadSpec,
    provider_id: &str,
) -> gen_core::Result<Option<Quant>> {
    let root = match &spec.weights {
        WeightsSource::Dir(root) => root,
        WeightsSource::File(_) => {
            return Err(gen_core::Error::Msg(format!(
                "{provider_id}: actual numeric tier requires a snapshot directory"
            )))
        }
    };
    let config = root.join("transformer/config.json");
    let packed = candle_gen::gen_core::__model_input_reader!(
std::fs::read_to_string(&config),
"crates/media/candle-gen/candle-gen-flux/src/memory_strategy.rs::snapshot_quant_tier::std::fs::read_to_string@25464",
ArtifactInput,
&config,
|__model_input_path| std::fs::read_to_string(__model_input_path)
)
        .ok()
        .and_then(|text| serde_json::from_str::<serde_json::Value>(&text).ok())
        .and_then(|value| candle_gen::quant::PackedConfig::from_config(&value));
    candle_gen::quant::packed_quant_tier(packed, provider_id, "transformer")
}

pub fn resolved_numeric_tier(
    spec: &LoadSpec,
    provider_id: &str,
) -> gen_core::Result<MemoryNumericTier> {
    Ok(MemoryNumericTier {
        precision: Precision::Bf16,
        quant: snapshot_quant_tier(spec, provider_id)?,
        component_precision_floors: &[],
    })
}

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

/// The Candle FLUX.1 memory profile (sc-27307): the artifact's packed transformer width names the
/// tier, the native-VAE refusals run after the shared pipeline admits, and the geometry is derived
/// from a resolved snapshot.
const MEMORY_PROFILE: ProviderMemoryProfile = ProviderMemoryProfile {
    tier: MemoryProfileTier::Resolved(profile_tier),
    rejection: gen_core::MemoryRejectionRendering::ValidationError,
    gates: MemoryProfileGates::after(native_route_gate),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..ProviderMemoryProfile::STANDARD
};

fn profile_tier(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    let provider_id = contract.provider_id.as_str();
    resolved_numeric_tier(spec, provider_id)
}

fn loaded_tier(loaded_quant: Option<Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: loaded_quant,
        component_precision_floors: &[],
    }
}

fn native_route_gate(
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
            "{provider_id}: PiD cannot consume the native FLUX VAE memory selection"
        )));
    }
    if let Some(low_res_ctx) = context.low_res_start() {
        if let Some(plan) = &low_res_ctx.plan {
            let variant = crate::Variant::from_model_id(provider_id).ok_or_else(|| {
                gen_core::Error::Unsupported(format!(
                    "{provider_id}: low_res_start is only supported on base FLUX.1 routes"
                ))
            })?;
            if context.geometry.reference_count > 0 || context.overlay.is_some() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: low_res_start cannot be combined with reference or control conditioning"
                )));
            }
            if plan.full_width != context.geometry.width
                || plan.full_height != context.geometry.height
            {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: low_res_start plan full geometry {}x{} does not match admitted {}x{}",
                    plan.full_width,
                    plan.full_height,
                    context.geometry.width,
                    context.geometry.height
                )));
            }
            evaluate_candle_flux1_low_res_admission(
                variant,
                context.predicted_peak_bytes,
                low_res_ctx.evidence_basis,
                context.budget,
                Some(plan),
                context.geometry.batch,
                &low_res_ctx.posture,
            )
            .map_err(|refusal| gen_core::Error::Unsupported(refusal.to_string()))?;
        }
    }
    Ok(())
}

pub(crate) fn validate_context(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
) -> gen_core::Result<()> {
    gen_core::standard_validate_context(
        &MEMORY_PROFILE,
        contract,
        context,
        loaded_tier(loaded_quant),
    )
}

pub(crate) fn admission_safety_check(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(
        &MEMORY_PROFILE,
        contract,
        context,
        loaded_tier(loaded_quant),
    )
}

pub(crate) fn flux_component_lifetimes() -> gen_core::ComponentLifetimes {
    gen_core::ComponentLifetimes::from_residency_surface(
        &crate::route_base(crate::Variant::Dev).structure.residency,
    )
}

pub fn decode_validator(
    provider_id: &'static str,
) -> impl Fn(bool, u32, u32) -> gen_core::Result<()> + 'static {
    move |use_pid, tile_edge, overlap| {
        if use_pid {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: PiD has no admitted FLUX VAE tile plan"
            )));
        }
        candle_gen::request_scope::validate_r2_decode_domain(
            provider_id,
            &gen_core::KL2D_16CH_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            Some(tile_edge),
            Some(overlap),
        )
    }
}

fn flux_low_res_request_validator(
    provider_id: &'static str,
    context: &MemoryRunContext,
) -> impl Fn(&GenerationRequest) -> gen_core::Result<()> + 'static {
    let geometry = context.geometry;
    let has_overlay = context.overlay.is_some();
    let predicted_peak_bytes = context.predicted_peak_bytes;
    let budget = context.budget;
    let low_res_context = context.low_res_start();
    move |request: &GenerationRequest| {
        let admitted_plan = low_res_context.as_ref().and_then(|ctx| ctx.plan.as_ref());
        let Some(spec) = &request.features.low_res_start else {
            if admitted_plan.is_some() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: request low_res_start plan changed after memory admission"
                )));
            }
            return Ok(());
        };
        let variant = crate::Variant::from_model_id(provider_id).ok_or_else(|| {
            gen_core::Error::Unsupported(format!(
                "{provider_id}: low_res_start is only supported on base FLUX.1 routes"
            ))
        })?;
        if geometry.reference_count > 0 || has_overlay {
            return Err(gen_core::Error::Unsupported(format!(
                "{provider_id}: low_res_start cannot be combined with reference or control conditioning"
            )));
        }
        let sigmas = crate::pipeline::base_schedule(variant, request)?;
        let executed_steps = sigmas.len().saturating_sub(1);
        let resolved_plan = spec.resolve_for_descriptor(
            &crate::descriptor_for(variant),
            request,
            executed_steps,
            crate::SIZE_MULTIPLE,
        )?;
        if let Some(expected_plan) = admitted_plan {
            if &resolved_plan != expected_plan {
                return Err(gen_core::Error::Unsupported(format!(
                    "{provider_id}: request low_res_start plan changed after memory admission"
                )));
            }
        }
        let (evidence_basis, posture) = match &low_res_context {
            Some(ctx) => (ctx.evidence_basis, ctx.posture),
            None => (
                gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES,
                gen_core::LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
            ),
        };
        evaluate_candle_flux1_low_res_admission(
            variant,
            predicted_peak_bytes,
            evidence_basis,
            budget,
            Some(&resolved_plan),
            geometry.batch,
            &posture,
        )
        .map_err(|refusal| gen_core::Error::Unsupported(refusal.to_string()))?;
        Ok(())
    }
}

pub(crate) fn begin_legacy_request(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Box<dyn MemoryRequestScope>> {
    let mut cfg = candle_gen::request_scope::CandleRequestScopeConfig::new(
        provider_id,
        device,
        context.geometry,
        contract.generation_memory(&context.selection),
        context.use_pid,
        TRANSFORMER_BLOCKS as usize,
        decode_validator(provider_id),
    )?;
    cfg.attention_chunk_size = contract
        .engages(context.selection.strategy, MemoryStrategy::BoundedAttention)
        .then_some(
            context
                .selection
                .parameters
                .attention_chunk_size
                .unwrap_or(ATTENTION_CHUNK_SIZE),
        );
    cfg.transformer_window = contract
        .engages(
            context.selection.strategy,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .then_some(context.selection.parameters.transformer_window_size)
        .flatten();
    cfg.set_request_validator(flux_low_res_request_validator(provider_id, context));
    Ok(Box::new(
        candle_gen::request_scope::CandleRequestScopeCore::new(cfg),
    ))
}

fn registered_scope(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    begin_legacy_request(provider_id, Device::Cpu, contract, context).map(Some)
}

pub(crate) fn prepare_admitted_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    let lifetimes = flux_component_lifetimes();
    let validator = flux_low_res_request_validator(provider_id, context);
    candle_gen::request_scope::prepare_candle_execution(
        MemorySafetyDecision::Accept,
        provider_id,
        device,
        contract,
        context,
        |plan| {
            Ok(plan
                .with_component_lifetimes(Some(lifetimes))
                .with_transformer_blocks(TRANSFORMER_BLOCKS as usize)?
                .with_request_validator(validator))
        },
    )
}

pub(crate) fn prepare_execution_for_loaded(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_quant: Option<Quant>,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    validate_context(contract, context, loaded_quant)?;
    prepare_admitted_execution(provider_id, device, contract, context)
}

fn registered_execution(
    provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_admitted_execution(provider_id, Device::Cpu, contract, context)
}

/// Execution handle for bespoke FLUX-backed routes that retain an exact admitted context (`SW-7014`).
pub fn reference_backbone_execution(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<gen_core::MemoryRunHandle<'static>> {
    prepare_admitted_execution(provider_id, device, contract, context)?.ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{provider_id}: missing FLUX reference-backbone execution handle"
        ))
    })
}

/// Request scope for bespoke FLUX-backed routes that retain an exact admitted context.
/// The owned scope carries the same rung parameters and geometry as registered FLUX renders.
pub fn reference_backbone_request_scope(
    provider_id: &'static str,
    device: Device,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> Box<dyn MemoryRequestScope> {
    begin_legacy_request(provider_id, device, contract, context)
        .expect("FLUX transformer block count fits CandleRequestScopeConfig")
}

/// Qualify the conservative transition bound for a Candle FLUX.1 (`flux1_schnell`, `flux1_dev`)
/// `low_res_start` trajectory (`§6.12`, `E4`, `SW-6941`).
///
/// Uses the variant's exact T5 sequence length (`256` for `flux1_schnell`, `512` for `flux1_dev`),
/// `16` latent channels, `/8` VAE spatial scale, `2x2` patch size, and `128` head dimension.
pub fn qualify_candle_flux1_low_res_transition_bound(
    variant: crate::Variant,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: gen_core::EvidencePeakBasis,
    plan: &gen_core::ResolvedLowResStartPlan,
    batch: u32,
) -> gen_core::Result<gen_core::LowResTransitionCoverageTrace> {
    gen_core::qualify_flux1_low_res_transition_bound(
        ordinary_t2i_peak_bytes,
        evidence_basis,
        plan,
        batch,
        16,
        8,
        2,
        variant.t5_max_len() as u32,
        128,
    )
}

/// Evaluate Candle FLUX.1 memory admission for a request with optional `low_res_start` (`§6.12`, `E4`, `SW-6941`).
///
/// - When `low_res_plan` is `None`, ordinary T2I admission is completely unchanged (`budget.fits(ordinary_t2i_peak_bytes)`).
/// - Under `LowResTransitionPricingPosture::ConditionalSixBufferIncrement`, admits at exact equality
///   (`17,651,074,970 + 4,718,592 = 17,655,793,562 B`) and refuses one byte below (`17,655,793,561 B`).
/// - Under `LowResTransitionPricingPosture::UnqualifiedRealEvidence`, refuses `low_res_start` fail-closed
///   with a typed reason before loading while ordinary T2I (`low_res_plan == None`) continues to admit unchanged.
pub fn evaluate_candle_flux1_low_res_admission(
    variant: crate::Variant,
    ordinary_t2i_peak_bytes: u64,
    evidence_basis: gen_core::EvidencePeakBasis,
    budget: gen_core::MemoryBudget,
    low_res_plan: Option<&gen_core::ResolvedLowResStartPlan>,
    batch: u32,
    posture: &gen_core::LowResTransitionPricingPosture,
) -> std::result::Result<
    gen_core::LowResTransitionAdmissionReceipt,
    gen_core::LowResTransitionAdmissionRefusal,
> {
    gen_core::evaluate_low_res_transition_admission(
        variant.model_id(),
        ordinary_t2i_peak_bytes,
        evidence_basis,
        budget,
        low_res_plan,
        batch,
        16,
        8,
        posture,
    )
}

pub(crate) fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

pub(crate) fn registered_valid_fixture(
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
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_execution,
    )
}

pub(crate) fn registered_begin_request(
    provider_id: &'static str,
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<Box<dyn MemoryRequestScope>>> {
    gen_core::standard_begin_request(
        &MEMORY_PROFILE,
        provider_id,
        spec,
        contract,
        context,
        registered_scope,
    )
}

#[cfg(test)]
#[allow(clippy::drop_non_drop)]
pub(crate) fn assert_conditioned_plan_trace(
    plan: &gen_core::RenderPlan,
    cancel: &gen_core::runtime::CancelFlag,
) {
    use gen_core::render::RenderPhaseIdentity;

    #[derive(Default)]
    struct Trace(Vec<(bool, MemoryPhase, MemoryGeometry)>);

    impl gen_core::PhaseObserver for Trace {
        fn on_enter_phase(
            &mut self,
            phase: MemoryPhase,
            identity: &RenderPhaseIdentity,
        ) -> gen_core::Result<()> {
            assert_eq!((identity.pass, identity.phase), (0, 0));
            self.0.push((true, phase, identity.geometry));
            Ok(())
        }
        fn on_leave_phase(&mut self, phase: MemoryPhase) -> gen_core::Result<()> {
            let geometry = self.0.last().unwrap().2;
            self.0.push((false, phase, geometry));
            Ok(())
        }
    }

    let mut trace = Trace::default();
    let run = gen_core::RenderRun::with_phase_observer(plan, cancel, Some(&mut trace));
    run.encode(|| Ok::<_, gen_core::Error>(())).unwrap();
    run.images_with_denoise_phases(
        &mut |_| {},
        |_| Ok::<_, gen_core::Error>(()),
        |_, _, _| {
            run.begin_denoise_phase(0)?;
            run.end_denoise_phase(0)?;
            Ok::<_, gen_core::Error>(())
        },
        |_, _, _| Ok::<_, gen_core::Error>(()),
    )
    .unwrap();
    drop(run);
    let geometry = trace.0[0].2;
    assert_eq!(
        (geometry.batch, geometry.frames, geometry.reference_count),
        (1, 1, 1)
    );
    assert_eq!(
        trace
            .0
            .iter()
            .map(|(enter, phase, _)| (*enter, *phase))
            .collect::<Vec<_>>(),
        vec![
            (true, MemoryPhase::Conditioning),
            (false, MemoryPhase::Conditioning),
            (true, MemoryPhase::Denoise),
            (false, MemoryPhase::Denoise),
            (true, MemoryPhase::Decode),
            (false, MemoryPhase::Decode),
        ]
    );
    assert!(trace.0.iter().all(|(_, _, actual)| *actual == geometry));
}

#[cfg(test)]
mod tests {
    use super::*;

    /// SW-7285: a stored GGML block is priced at its stored bytes on the GGML loaders (DiT / text
    /// encoders) and at its dequantized dense `[rows, cols]` matrix on the VAE, which dequantizes
    /// it; a dense leaf keeps the activation width. Header-only.
    #[test]
    fn stored_ggml_blocks_are_priced_per_component_residency() {
        use candle_gen::candle_core::{DType, Device, Tensor};
        let tmp = tempfile::tempdir().unwrap();
        let path = tmp.path().join("vae.safetensors");
        candle_gen::candle_core::safetensors::save(
            &std::collections::HashMap::from([
                (
                    "mid.attn.to_q.weight".to_owned(),
                    Tensor::zeros((8, 4, 20), DType::U8, &Device::Cpu).unwrap(),
                ),
                (
                    "mid.norm.weight".to_owned(),
                    Tensor::zeros(8, DType::F32, &Device::Cpu).unwrap(),
                ),
            ]),
            &path,
        )
        .unwrap();
        let norm = 8 * float_width();
        assert_eq!(
            resident_component_bytes(&path, PackedResidency::Ggml).unwrap(),
            8 * 4 * 20 + norm
        );
        assert_eq!(
            resident_component_bytes(&path, PackedResidency::DequantizedDense).unwrap(),
            8 * 128 * float_width() + norm
        );
    }

    #[test]
    fn conditioned_public_modes_are_provider_specific() {
        for mode in [
            MemoryMode::TextToImage,
            MemoryMode::Other("character_image".into()),
        ] {
            assert!(accepts_ip_public_mode(&mode), "IP {mode:?}");
            assert!(accepts_control_public_mode(&mode), "Control {mode:?}");
        }
        let style = MemoryMode::Other("style_variations".into());
        assert!(
            !accepts_ip_public_mode(&style),
            "IP style is not a public route"
        );
        assert!(accepts_control_public_mode(&style), "Control style route");
        for mode in [
            MemoryMode::ImageToImage,
            MemoryMode::Edit,
            MemoryMode::Other("unregistered_mode".into()),
        ] {
            assert!(!accepts_ip_public_mode(&mode), "IP {mode:?}");
            assert!(!accepts_control_public_mode(&mode), "Control {mode:?}");
        }
    }
    use gen_core::{MemorySelection, MemoryStrategyParameters};

    /// AC (epic SC-22657, E2): the FLUX.1 contract publishes the geometry the loader actually
    /// builds — the `flux::model::Config` trunk, the snapshot's own double/single block counts, and
    /// the native VAE's latent axes — passes the shared facts conformance check, and stays empty on
    /// the weights-free surface whose sentinel root is not on disk.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        fn expected(transformer_blocks: u32) -> gen_core::MemoryArchitectureFacts {
            gen_core::MemoryArchitectureFacts {
                // `flux::model::Config::dev()`: `num_heads 24`, `hidden_size 3072 / 24 = 128`.
                attention_heads: Some(24),
                head_dim: Some(128),
                transformer_blocks: Some(transformer_blocks),
                // FLUX packs 2x2 outside the DiT (`in_channels 64 = 16 * 2 * 2`).
                patch_size: Some(2),
                // `vae::native::Config::dev().z_channels`.
                latent_channels: Some(16),
                // `ch_mult [1, 2, 4, 4]` — four stages, three halvings.
                vae_spatial_scale: Some(8),
                // Structurally absent: the FLUX.1 image autoencoder has no temporal axis.
                vae_temporal_scale: None,
                // `DType::BF16`.
                activation_dtype_width: Some(2),
            }
        }

        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("flux1-architecture-facts");
        std::fs::create_dir_all(root.join("transformer")).unwrap();
        // No `transformer/config.json` at all: the block counts fall back to the reference
        // constants, exactly as `pipeline.rs::dit_block_counts` does.
        let bfl = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_load_shape(LoadShape::DeferredMaterialization);
        for id in ["flux1_dev", "flux1_schnell"] {
            let contract = provider_contract(id, &bfl).unwrap();
            assert_eq!(
                contract.architecture_facts,
                expected(19 + 38),
                "{id} BFL-layout architecture facts"
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }

        // The diffusers layout declares its own counts, and those are what the loader builds.
        std::fs::write(
            root.join("transformer/config.json"),
            br#"{"num_layers": 17, "num_single_layers": 33}"#,
        )
        .unwrap();
        let contract = provider_contract("flux1_dev", &bfl).unwrap();
        assert_eq!(contract.architecture_facts, expected(17 + 33));
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // ...but NOT the heads or the head width (SC-22667): `dit_block_counts` threads only the
        // two block counts into the trunk, so a config declaring a different attention shape still
        // builds the preset's 24 x 128 and must be priced as such. Mutation that fails this:
        // reading `num_attention_heads` / `attention_head_dim` back out of the config with the
        // preset as a fallback (the shape under review).
        std::fs::write(
            root.join("transformer/config.json"),
            br#"{"num_layers": 19, "num_single_layers": 38,
                 "num_attention_heads": 12, "attention_head_dim": 256}"#,
        )
        .unwrap();
        let contract = provider_contract("flux1_dev", &bfl).unwrap();
        assert_eq!(contract.architecture_facts.attention_heads, Some(24));
        assert_eq!(contract.architecture_facts.head_dim, Some(128));
        assert_eq!(contract.architecture_facts, expected(19 + 38));
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        // Restore the layout the remaining assertions were written against.
        std::fs::write(
            root.join("transformer/config.json"),
            br#"{"num_layers": 17, "num_single_layers": 33}"#,
        )
        .unwrap();

        // `patch_size` is DERIVED, not asserted: the trunk's own `in_channels` over the latent
        // channel count is the packing area, and the published axis is its square root.
        let dit = crate::pipeline::flux_config(crate::Variant::Dev);
        let vae = crate::vae::native::Config::dev();
        let patch = contract.architecture_facts.patch_size.unwrap() as usize;
        assert_eq!(
            dit.in_channels,
            vae.z_channels * patch * patch,
            "the published patch size must be the one the trunk's input width implies"
        );

        // The registry's weights-free surface resolves nothing on disk, so no axis is knowable.
        let weights_free = LoadSpec::new(WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ));
        let contract = provider_contract("flux1_dev", &weights_free).unwrap();
        assert!(contract.architecture_facts.is_empty());
        // A weights-free contract legitimately declares nothing, so the E2 config-derived gate does
        // not apply to it; the byte-decomposition half of the conformance walk still does.
        gen_core_testkit::assert_memory_contract_asset_facts_conform(&contract);

        // A FULL black-forest-labs snapshot ships the root single file AND the diffusers subdirs.
        // `uses_diffusers_layout` keeps it on the stock loader, which builds `FluxDit` from the
        // preset — so the config's counts must NOT be published for it (SC-22667).
        // Mutation that reds this: reading `af::component_config` unconditionally, the shape under
        // review.
        write_control(&root.join("flux1-dev.safetensors"));
        let contract = provider_contract("flux1_dev", &bfl).unwrap();
        assert_eq!(
            contract.architecture_facts,
            expected(19 + 38),
            "a full BFL snapshot builds the preset trunk, not the diffusers config's 17 + 33"
        );
        // Schnell has its own root filename, so the same tree is still a diffusers snapshot for it.
        assert_eq!(
            provider_contract("flux1_schnell", &bfl)
                .unwrap()
                .architecture_facts,
            expected(17 + 33)
        );
    }

    /// AC (epic SC-22657, E1): the priced components are the ones this snapshot's loader resolves.
    ///
    /// The stock black-forest-labs layout reads the DiT from the root
    /// `flux1-{dev,schnell}.safetensors` and the VAE from the root `ae.safetensors`
    /// (`pipeline::load_stock_components` / `flux1_load::{dit_vb, vae}`), so naming only the
    /// diffusers `transformer/` + `vae/` subdirs published **zero** transformer and decoder bytes
    /// for every BFL snapshot — a base total made entirely of text encoders.
    ///
    /// *Mutation that reds this:* pricing through
    /// `PerComponentBytes::from_spec_subdirs(spec, .., &["transformer"], &["vae"])` on both
    /// layouts, the shape under review.
    /// Write a valid safetensors file whose tensors are `(name, dtype, shape)`, zero-filled. Only
    /// the header matters to the pricing seam, but the data region is real so the file parses.
    fn write_typed(path: &std::path::Path, tensors: &[(&str, &str, &[usize])]) {
        let width = |dtype: &str| match dtype {
            "F16" | "BF16" => 2_usize,
            "F32" | "U32" => 4,
            other => panic!("unsupported fixture dtype {other}"),
        };
        let mut offset = 0_usize;
        let entries = tensors
            .iter()
            .map(|(name, dtype, shape)| {
                let bytes = shape.iter().product::<usize>() * width(dtype);
                let entry = format!(
                    r#""{name}":{{"dtype":"{dtype}","shape":{shape:?},"data_offsets":[{offset},{}]}}"#,
                    offset + bytes
                );
                offset += bytes;
                entry
            })
            .collect::<Vec<_>>()
            .join(",");
        let mut header = format!("{{{entries}}}").into_bytes();
        while !header.len().is_multiple_of(8) {
            header.push(b' ');
        }
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend(header);
        bytes.extend(std::iter::repeat_n(0_u8, offset));
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn the_stock_bfl_layout_prices_its_root_dit_and_ae_checkpoints() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path().join("flux1-bfl-priced");
        // Distinct sizes so a swapped component assignment cannot pass. The two CLIP/T5 files and
        // the DiT ship bf16, exactly as the hosted snapshots do.
        write_typed(
            &root.join("text_encoder/model.safetensors"),
            &[("text_model.w", "BF16", &[8, 4])],
        );
        write_typed(
            &root.join("text_encoder_2/model.safetensors"),
            &[("shared.weight", "BF16", &[16, 4])],
        );
        write_typed(
            &root.join("flux1-dev.safetensors"),
            &[("img_in.weight", "BF16", &[32, 64])],
        );
        // The stock BFL `ae.safetensors` is F32 on disk (335_304_388 B, 244 F32 tensors on both the
        // dev and schnell snapshots) and is materialized at bf16: half its file size resident.
        write_typed(
            &root.join("ae.safetensors"),
            &[("decoder.conv_in.weight", "F32", &[16, 8])],
        );
        let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_load_shape(LoadShape::DeferredMaterialization);

        let facts = provider_contract("flux1_dev", &spec).unwrap().asset_facts;
        assert_eq!(facts.conditioning_bytes, 8 * 4 * 2 + 16 * 4 * 2);
        assert_eq!(
            facts.transformer_bytes,
            32 * 64 * 2,
            "the root BFL DiT checkpoint is the transformer this layout loads"
        );
        assert!(
            gen_core::weightsmeta::safetensors_path_bytes(root.join("ae.safetensors")) > 16 * 8 * 4,
            "fixture sanity: the F32 file on disk (plus its header) is what the old sum priced"
        );
        assert_eq!(
            facts.decoder_bytes,
            16 * 8 * 2,
            "the root ae.safetensors is the decoder this layout loads, resident at bf16, not at \
             its F32 file size"
        );
        assert_eq!(
            facts.base_bytes,
            facts.conditioning_bytes + facts.transformer_bytes + facts.decoder_bytes
        );
        gen_core_testkit::assert_memory_contract_asset_facts_conform(
            &provider_contract("flux1_dev", &spec).unwrap(),
        );

        // The diffusers layout still prices its component subdirs, at the same resident widths.
        let diffusers = tmp.path().join("flux1-diffusers-priced");
        write_typed(
            &diffusers.join("text_encoder/model.safetensors"),
            &[("text_model.w", "BF16", &[8, 4])],
        );
        write_typed(
            &diffusers.join("text_encoder_2/model.safetensors"),
            &[("shared.weight", "BF16", &[16, 4])],
        );
        write_typed(
            &diffusers.join("transformer/model.safetensors"),
            &[("x_embedder.weight", "BF16", &[32, 32])],
        );
        write_typed(
            &diffusers.join("vae/model.safetensors"),
            &[("decoder.conv_in.weight", "F32", &[8, 8])],
        );
        let facts = provider_contract(
            "flux1_dev",
            &LoadSpec::new(WeightsSource::Dir(diffusers))
                .with_load_shape(LoadShape::DeferredMaterialization),
        )
        .unwrap()
        .asset_facts;
        assert_eq!(facts.transformer_bytes, 32 * 32 * 2);
        assert_eq!(facts.decoder_bytes, 8 * 8 * 2);
        assert_eq!(
            facts.base_bytes,
            8 * 4 * 2 + 16 * 4 * 2 + 32 * 32 * 2 + 8 * 8 * 2
        );
    }

    /// AC (epic SC-22657, E3): the packed q4/q8 diffusers tiers `snapshot_quant_tier` admits are
    /// priced at what their loaders leave resident, not at the on-disk sum of the MLX triples.
    ///
    /// A `[64, 128]` Q4 projection ships as `64 x 16` U32 codes + two `[64, 2]` f16 sidecars
    /// (4_608 B); `QLinear::linear_detect` repacks it into one `Q4_1` `QTensor` of `64 * 128 / 32`
    /// blocks x 20 B = 5_120 B (~11% more than the file). Q8 ships `64 x 32` codes (8_704 B on
    /// disk with sidecars) and lands as `Q8_0`: 256 blocks x 34 B = 8_704 B. The VAE's packed
    /// mid-block projection is dequantized to a dense bf16 `[64, 128]` matrix (16_384 B) by
    /// `vae_vb_dequantized` before the stock `AutoEncoderKL` reads it.
    ///
    /// *Mutations that red this:* the raw `PerComponentBytes::from_root_subdirs` sum (the shape
    /// under review); pricing a packed `.weight` at `header.data_bytes`; pricing the VAE's triple
    /// as a GGML `QTensor` instead of the dense matrix it becomes.
    #[test]
    fn packed_diffusers_tiers_price_the_repacked_qtensors_and_the_dequantized_vae() {
        for (bits, packed_columns, expected_projection, expected_quant) in [
            (4_usize, 16_usize, 64 * 128 / 32 * 20_u64, Quant::Q4),
            (8, 32, 64 * 128 / 32 * 34, Quant::Q8),
        ] {
            let tmp = tempfile::tempdir().unwrap();
            let root = tmp.path().join(format!("flux1-packed-q{bits}"));
            std::fs::create_dir_all(root.join("transformer")).unwrap();
            std::fs::write(
                root.join("transformer/config.json"),
                format!(
                    r#"{{"num_layers":19,"num_single_layers":38,"quantization":{{"bits":{bits},"group_size":64}}}}"#
                ),
            )
            .unwrap();
            // One `[64, 128]` MLX packed triple (`packed` = its base and U32 column count) plus
            // dense bf16 tensors, written as one component file.
            fn write_component(
                root: &std::path::Path,
                relative: &str,
                packed: Option<(&str, usize)>,
                dense: &[(&str, &str, &[usize])],
            ) {
                let mut tensors: Vec<(String, &str, Vec<usize>)> = Vec::new();
                if let Some((base, packed_columns)) = packed {
                    tensors.push((format!("{base}.weight"), "U32", vec![64, packed_columns]));
                    tensors.push((format!("{base}.scales"), "F16", vec![64, 2]));
                    tensors.push((format!("{base}.biases"), "F16", vec![64, 2]));
                }
                for (name, dtype, shape) in dense {
                    tensors.push(((*name).to_owned(), dtype, shape.to_vec()));
                }
                let borrowed = tensors
                    .iter()
                    .map(|(name, dtype, shape)| (name.as_str(), *dtype, shape.as_slice()))
                    .collect::<Vec<_>>();
                write_typed(&root.join(relative), &borrowed);
            }
            write_component(
                &root,
                "transformer/model.safetensors",
                Some(("x_embedder", packed_columns)),
                &[("x_embedder.bias", "BF16", &[64])],
            );
            write_component(
                &root,
                "text_encoder_2/model.safetensors",
                Some(("shared", packed_columns)),
                &[("final_layer_norm.weight", "BF16", &[16])],
            );
            write_component(
                &root,
                "text_encoder/model.safetensors",
                None,
                &[("text_model.w", "BF16", &[4, 4])],
            );
            write_component(
                &root,
                "vae/model.safetensors",
                Some(("decoder.mid_block.attentions.0.to_q", packed_columns)),
                &[("decoder.conv_in.weight", "BF16", &[2, 2])],
            );
            let spec = LoadSpec::new(WeightsSource::Dir(root.clone()))
                .with_load_shape(LoadShape::DeferredMaterialization);
            let (_, tier) = evidence_identity_and_tier(crate::FLUX1_DEV_ID, &spec).unwrap();
            assert_eq!(
                tier.quant,
                Some(expected_quant),
                "the tier this snapshot loads as"
            );

            let facts = provider_contract(crate::FLUX1_DEV_ID, &spec)
                .unwrap()
                .asset_facts;
            assert_eq!(
                facts.transformer_bytes,
                expected_projection + 64 * 2,
                "q{bits}: one repacked QTensor plus the dense bf16 bias"
            );
            assert_eq!(
                facts.conditioning_bytes,
                expected_projection + 16 * 2 + 4 * 4 * 2,
                "q{bits}: the packed T5 embedding table is a resident QTensor; CLIP is dense bf16"
            );
            assert_eq!(
                facts.decoder_bytes,
                64 * 128 * 2 + 2 * 2 * 2,
                "q{bits}: the VAE's packed projection is dequantized to a dense bf16 [64, 128]"
            );
            assert_eq!(
                facts.base_bytes,
                facts.conditioning_bytes + facts.transformer_bytes + facts.decoder_bytes
            );
            let on_disk = PerComponentBytes::from_root_subdirs(
                &root,
                &["text_encoder", "text_encoder_2"],
                &["transformer"],
                &["vae"],
            );
            if bits == 4 {
                // 5 bits per element resident vs 4.5 on disk: the under-declaration the raw
                // file-size sum carried (Q8_0's 34 B / 32 happens to equal its file bytes).
                assert!(
                    facts.transformer_bytes > on_disk.dit,
                    "q4: the resident Q4_1 QTensor is larger than the packed file it came from"
                );
            }
            gen_core_testkit::assert_memory_contract_asset_facts_conform(
                &provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap(),
            );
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

    fn spec(tmp: &tempfile::TempDir) -> LoadSpec {
        let root = tmp.path().join("flux1-candle-memory-spec");
        for component in ["text_encoder", "text_encoder_2", "transformer", "vae"] {
            let dir = root.join(component);
            std::fs::create_dir_all(&dir).unwrap();
            write_control(&dir.join("model.safetensors"));
        }
        LoadSpec::new(WeightsSource::Dir(root.clone()))
            .with_offload_policy(gen_core::OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization)
    }

    fn selection(strategy: MemoryStrategy) -> MemorySelection {
        let mut parameters = MemoryStrategyParameters::default();
        if strategy as u8 >= MemoryStrategy::BoundedDecode as u8 {
            parameters.decode_tile_edge = Some(DECODE_TILE_EDGE);
            parameters.decode_overlap = Some(DECODE_OVERLAP);
        }
        if strategy as u8 >= MemoryStrategy::BoundedAttention as u8 {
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
                quant: None,
                component_precision_floors: &[],
            },
        }
    }

    #[test]
    fn schnell_and_dev_publish_the_same_full_cuda_ladder() {
        let tmp = tempfile::tempdir().unwrap();
        for id in [crate::FLUX1_SCHNELL_ID, crate::FLUX1_DEV_ID] {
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
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .parameters
                    .transformer_window_sizes,
                TRANSFORMER_WINDOW_SIZES
            );
        }
    }

    #[test]
    fn every_optimized_selection_is_staged_and_exactly_parameterized() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let (identity, tier) = evidence_identity_and_tier(crate::FLUX1_DEV_ID, &spec).unwrap();
        assert_eq!(identity.fingerprint, CALIBRATION_FINGERPRINT);
        assert_eq!(tier.quant, None);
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
        }
    }

    #[test]
    fn exact_control_and_ip_load_specs_keep_rung_four_and_price_the_resident_overlay() {
        let tmp = tempfile::tempdir().unwrap();
        let overlay_root_tmp = tempfile::tempdir().unwrap();
        let overlay_root = overlay_root_tmp.path().to_path_buf();
        let control_path = overlay_root.join("control.safetensors");
        let ip_path = overlay_root.join("ip_adapter.safetensors");
        write_control(&control_path);
        write_control(&ip_path);

        for (source, kind) in [
            (
                WeightsSource::File(control_path.clone()),
                MemoryComponentKind::ControlBranch,
            ),
            (
                WeightsSource::File(ip_path.clone()),
                MemoryComponentKind::IpAdapter,
            ),
        ] {
            let mut exact = spec(&tmp);
            match kind {
                MemoryComponentKind::ControlBranch => exact.control = Some(source),
                MemoryComponentKind::IpAdapter => exact.ip_adapter = Some(source),
                _ => unreachable!(),
            }
            let contract = provider_contract(crate::FLUX1_DEV_ID, &exact).unwrap();
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented
            );
            assert!(contract.conformance_errors().is_empty());
            assert!(contract.asset_facts.overlay_bytes > 0);
            assert_eq!(contract.resident_components().len(), 1);
            assert_eq!(contract.resident_components()[0].kind, kind);
            assert_eq!(contract.resident_components()[0].bounded_by, None);
        }

        let mut combined = spec(&tmp);
        combined.control = Some(WeightsSource::File(control_path));
        combined.ip_adapter = Some(WeightsSource::File(ip_path));
        assert_eq!(
            provider_contract(crate::FLUX1_DEV_ID, &combined)
                .unwrap()
                .capability(MemoryStrategy::BoundedTransformerResidency)
                .unwrap()
                .support,
            MemoryStrategySupport::Missing,
            "combined XLabs+control is not an implemented SC-15823 route"
        );
    }

    #[test]
    fn packed_q4_q8_evidence_identity_uses_snapshot_tier_not_request_hint() {
        let root_tmp = tempfile::tempdir().unwrap();
        let root = root_tmp.path().to_path_buf();
        let transformer = root.join("transformer");
        std::fs::create_dir_all(&transformer).unwrap();

        for (bits, expected) in [(4, Quant::Q4), (8, Quant::Q8)] {
            std::fs::write(
                transformer.join("config.json"),
                format!(r#"{{"num_layers":19,"quantization":{{"bits":{bits},"group_size":64}}}}"#),
            )
            .unwrap();
            let packed = LoadSpec::new(WeightsSource::Dir(root.clone()))
                .with_offload_policy(gen_core::OffloadPolicy::Sequential)
                .with_load_shape(LoadShape::DeferredMaterialization);
            assert_eq!(packed.quantize, None, "packed tier is not a request hint");

            let (identity, tier) =
                evidence_identity_and_tier(crate::FLUX1_SCHNELL_ID, &packed).unwrap();
            assert_eq!(identity.fingerprint, CALIBRATION_FINGERPRINT);
            assert_eq!(identity.load_shape, LoadShape::DeferredMaterialization);
            assert_eq!(tier.precision, Precision::Bf16);
            assert_eq!(tier.quant, Some(expected));
        }
    }

    #[test]
    fn stale_identity_and_pid_are_rejected_before_execution() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_SCHNELL_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .pop()
        .unwrap();
        fixture.context.calibration_fingerprint = "stale-flux1-calibration".into();
        assert!(matches!(
            registered_safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Reject { .. }
        ));
        fixture.context.calibration_fingerprint = CALIBRATION_FINGERPRINT.into();
        fixture.context.use_pid = true;
        assert!(matches!(
            registered_safety_check(&spec, &contract, &fixture.context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn scope_covers_both_57_block_namespaces_and_cleanup() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .pop()
        .unwrap();
        fixture.context.selection.parameters.transformer_window_size = Some(1);
        let mut scope =
            registered_begin_request(crate::FLUX1_DEV_ID, &spec, &contract, &fixture.context)
                .unwrap()
                .unwrap();
        scope.configure_request(&mut fixture.request).unwrap();
        scope.materialize_transformer_window(0, 1).unwrap();
        scope.materialize_transformer_window(56, 1).unwrap();
        scope.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(scope.finish(MemoryRunOutcome::Complete).is_err());
    }

    #[test]
    fn sw_6941_b4_candle_flux1_exact_fit_one_byte_under_fail_closed_and_two_phase_scope_trace() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .pop()
        .unwrap();
        fixture.context.selection.parameters.transformer_window_size = Some(1);
        fixture.request.prompt = "sw-6941 two-phase trace".into();
        fixture.request.width = 1024;
        fixture.request.height = 1024;
        fixture.request.steps = Some(8);
        fixture.request.features.low_res_start = Some(gen_core::LowResStartSpec::new(4, Some(0.5)));

        let plan = crate::compile_base_plan(crate::Variant::Dev, &fixture.request).unwrap();
        let low_res = plan
            .low_res_start()
            .copied()
            .expect("low_res_start resolved");
        assert_eq!((low_res.low_width, low_res.low_height), (512, 512));
        assert_eq!((low_res.full_width, low_res.full_height), (1024, 1024));

        // 1. Exact-fit (17,655,793,562 B) and 1-byte-under (17,655,793,561 B) against the
        // SC-15823 Candle flux1_dev q4 1024x1024 T2I ordinary peak (17,651,074,970 B) + 4,718,592 B.
        let basis = gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES;
        let exact_budget = gen_core::MemoryBudget {
            total_bytes: gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        let exact_receipt = evaluate_candle_flux1_low_res_admission(
            crate::Variant::Dev,
            gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            exact_budget,
            Some(&low_res),
            1,
            &gen_core::LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
        )
        .expect("exact fit at 17,655,793,562 B must admit");
        assert_eq!(exact_receipt.required_peak_bytes, 17_655_793_562);

        let one_under_budget = gen_core::MemoryBudget {
            total_bytes: gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            evaluate_candle_flux1_low_res_admission(
                crate::Variant::Dev,
                gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                one_under_budget,
                Some(&low_res),
                1,
                &gen_core::LowResTransitionPricingPosture::ConditionalSixBufferIncrement,
            )
            .unwrap_err(),
            gen_core::LowResTransitionAdmissionRefusal::ExceedsEffectiveBudget {
                route_id: crate::FLUX1_DEV_ID.into(),
                required_peak_bytes: 17_655_793_562,
                effective_budget_bytes: 17_655_793_561,
                deficit_bytes: 1,
            }
        );

        // 2. Real-evidence fail-closed posture: refuses the new unpriced cell for `low_res_start`
        // before loading, while leaving ordinary T2I admission (`low_res_plan: None`) unchanged!
        let large_budget = gen_core::MemoryBudget {
            total_bytes: 24 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert!(matches!(
            evaluate_candle_flux1_low_res_admission(
                crate::Variant::Dev,
                gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                large_budget,
                Some(&low_res),
                1,
                &gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
            ),
            Err(gen_core::LowResTransitionAdmissionRefusal::UnpricedTransitionIncrementsOnWholeRequestEvidence { .. })
        ));
        let ordinary_t2i = evaluate_candle_flux1_low_res_admission(
            crate::Variant::Dev,
            gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
            basis,
            gen_core::MemoryBudget {
                total_bytes: gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            None,
            1,
            &gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        )
        .expect("ordinary T2I must remain completely unchanged");
        assert!(!ordinary_t2i.low_res_active);
        assert_eq!(
            ordinary_t2i.required_peak_bytes,
            gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES
        );

        // 3. Qualified conservative bound for both `flux1_dev` and `flux1_schnell`:
        for variant in [crate::Variant::Dev, crate::Variant::Schnell] {
            let trace = qualify_candle_flux1_low_res_transition_bound(
                variant,
                gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                &low_res,
                1,
            )
            .unwrap();
            let bound = trace.total_bounded_peak_bytes().unwrap();
            let posture =
                gen_core::LowResTransitionPricingPosture::QualifiedConservativeBound(trace);
            assert!(evaluate_candle_flux1_low_res_admission(
                variant,
                gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES,
                basis,
                gen_core::MemoryBudget {
                    total_bytes: bound,
                    committed_bytes: 0,
                    reclaimable_bytes: 0,
                    reserved_headroom_bytes: 0,
                },
                Some(&low_res),
                1,
                &posture,
            )
            .is_ok());
        }

        // 4. MEM-5 two-phase execution identity lifecycle and rung persistence across phases:
        let mut handle = prepare_admitted_execution(
            crate::FLUX1_DEV_ID,
            Device::Cpu,
            &contract,
            &fixture.context,
        )
        .unwrap()
        .unwrap();
        handle.apply_to_request(&mut fixture.request).unwrap();
        {
            let mut observer = handle
                .execution()
                .observer()
                .with_decode_validator(decode_validator(crate::FLUX1_DEV_ID));
            let events = gen_core::trace_planned_low_res_phase_lifecycle(
                &plan,
                &fixture.request.cancel,
                &mut observer,
                Some(ATTENTION_CHUNK_SIZE),
                Some((0, 1)),
                Some((DECODE_TILE_EDGE, DECODE_OVERLAP)),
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
        handle.finish(MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn sw_7216_registered_safety_check_and_configure_request_enforce_low_res_transition_pricing() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .pop()
        .unwrap();
        fixture.context.selection.parameters.transformer_window_size = Some(1);
        fixture.context.predicted_peak_bytes =
            gen_core::CANDLE_FLUX1_DEV_Q4_1024_ORDINARY_PEAK_BYTES;
        fixture.request.prompt = "sw-7216 admission pricing".into();
        fixture.request.width = 1024;
        fixture.request.height = 1024;
        fixture.request.steps = Some(8);
        fixture.request.features.low_res_start = Some(gen_core::LowResStartSpec::new(4, Some(0.5)));

        let plan = crate::compile_base_plan(crate::Variant::Dev, &fixture.request).unwrap();
        let low_res = *plan.low_res_start().expect("low_res_start resolved");
        let basis = gen_core::EvidencePeakBasis::WHOLE_REQUEST_HIGH_WATER_COPIED_TO_PHASES;

        // 1. Exact fit at 17,655,793,562 B admits through both registered_safety_check and configure_request:
        let mut exact_ctx = fixture.context.clone().with_low_res_start_plan(low_res);
        exact_ctx.budget = gen_core::MemoryBudget {
            total_bytes: gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES,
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

        // 2. One byte under (17,655,793,561 B): ordinary T2I (17,651,074,970 B) still admits,
        // but low_res_start is refused by BOTH registered_safety_check (when bound on context)
        // AND the request validator (configure_request / apply_to_request, even on ordinary context):
        let mut one_under_t2i_ctx = fixture.context.clone();
        one_under_t2i_ctx.budget = gen_core::MemoryBudget {
            total_bytes: gen_core::CANDLE_FLUX1_DEV_Q4_1024_CONDITIONAL_LOW_RES_PEAK_BYTES - 1,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            registered_safety_check(&spec, &contract, &one_under_t2i_ctx),
            MemorySafetyDecision::Accept,
            "ordinary T2I at 17,651,074,970 B fits 17,655,793,561 B"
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

        // 3. UnqualifiedRealEvidence posture: ordinary T2I is admitted, low_res_start is refused fail-closed,
        // even after evidence_revision is overwritten:
        let mut unqualified_posture_ctx = fixture.context.clone().with_low_res_start_posture(
            basis,
            gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        );
        unqualified_posture_ctx.evidence_revision =
            "ios-device-anchor:rewritten-revision".to_owned();
        unqualified_posture_ctx.budget = gen_core::MemoryBudget {
            total_bytes: 24 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        };
        assert_eq!(
            registered_safety_check(&spec, &contract, &unqualified_posture_ctx),
            MemorySafetyDecision::Accept
        );
        let mut unqualified_scope = registered_begin_request(
            crate::FLUX1_DEV_ID,
            &spec,
            &contract,
            &unqualified_posture_ctx,
        )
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
        // (`overlay: Some("control")`) is accepted by safety_check and configure_request when the
        // request is ordinary, and refused only when a plan is attached or the request enables
        // low_res_start:
        let control_spec = spec
            .clone()
            .with_control(WeightsSource::File("/tmp/flux-control.safetensors".into()));
        let control_contract = provider_contract(crate::FLUX1_DEV_ID, &control_spec).unwrap();
        let mut control_fixture = registered_valid_fixture(
            &control_spec,
            &control_contract,
            MemoryStrategy::StagedResidency,
        )
        .unwrap()
        .remove(0);
        control_fixture.context.overlay = Some("control".to_owned());
        control_fixture.context.has_reference = true;
        control_fixture.context.geometry.reference_count = 1;
        control_fixture.request.conditioning = vec![gen_core::Conditioning::Control {
            image: gen_core::Image {
                width: 16,
                height: 16,
                pixels: vec![0; 16 * 16 * 3],
            },
            kind: gen_core::ControlKind::Pose,
            scale: Some(1.0),
        }];
        control_fixture.context = control_fixture.context.with_low_res_start_posture(
            basis,
            gen_core::LowResTransitionPricingPosture::UnqualifiedRealEvidence,
        );
        assert_eq!(
            registered_safety_check(&control_spec, &control_contract, &control_fixture.context),
            MemorySafetyDecision::Accept,
            "ordinary control-conditioned context with posture-only attachment must pass safety_check"
        );
        let mut control_scope = registered_begin_request(
            crate::FLUX1_DEV_ID,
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
            Some(gen_core::LowResStartSpec::new(4, Some(0.5)));
        let control_err = control_scope
            .configure_request(&mut low_res_control_req)
            .expect_err(
                "control request enabling low_res_start must be refused at configure_request",
            );
        assert!(
            control_err.to_string().contains(
                "low_res_start cannot be combined with reference or control conditioning"
            ),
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
                if reason.contains("low_res_start cannot be combined with reference or control conditioning")
        ));
    }

    #[test]
    fn sw_7014_candle_flux1_prepare_execution_lifetimes_domains_negative_scope_and_conformance() {
        use gen_core::{
            render::RenderPhaseIdentity, CfgBatching, ComponentResidencyPolicy, FfnChunk,
            GraphEvalCadence, PhaseObserver, PrefixKvCacheMode, ResidencyPhaseKind,
        };

        let forbidden = concat!("struct ", "FluxMemoryScope");
        assert!(!include_str!("memory_strategy.rs").contains(forbidden));
        assert!(!include_str!("lib.rs").contains("FluxMemoryScope"));
        assert!(!include_str!("ip_provider.rs").contains("FluxMemoryScope"));
        assert!(!include_str!("control_provider.rs").contains("FluxMemoryScope"));

        let lifetimes = flux_component_lifetimes();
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

        let tmp = tempfile::tempdir().unwrap();
        let spec = spec(&tmp);
        let contract = provider_contract(crate::FLUX1_DEV_ID, &spec).unwrap();
        let mut fixture = registered_valid_fixture(
            &spec,
            &contract,
            MemoryStrategy::BoundedTransformerResidency,
        )
        .unwrap()
        .remove(0);

        let cadence = GraphEvalCadence::new(3).unwrap();
        let ffn_chunk = FfnChunk::new(8).unwrap();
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
            observer.on_leave_phase(MemoryPhase::Denoise).unwrap();
            assert_eq!(
                observer.recorded_render_phases(),
                &[(MemoryPhase::Denoise, id)]
            );
        }
        handle.finish(MemoryRunOutcome::Complete).unwrap();

        let registry = crate::register_memory_contract_surfaces(crate::register_providers(
            gen_core::ProviderRegistryBuilder::new(),
        ))
        .build()
        .unwrap();
        gen_core_testkit::memory_execution_registry_conformance(&registry, &spec);
    }
}
