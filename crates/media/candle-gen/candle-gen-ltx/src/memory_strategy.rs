//! Request-scoped memory admission for the released Candle/CUDA LTX q4 I2V and first/last-frame
//! tiers (SC-20772, SC-20773).
//!
//! This is intentionally a narrow contract: it is the split `q4/` tier that this provider loads
//! through `tier::TierPaths`, with either one fitted I2V image reference or two ordered fitted
//! first/last keyframes at strength 1.0. Dense and q8 snapshots remain usable as historical
//! generator routes, but cannot borrow this q4 evidence.

pub(crate) mod carry;

use candle_gen::candle_core::Device;
use candle_gen::gen_core::{
    self, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts, MemoryCalibrationIdentity,
    MemoryContractSurfaceSelector, MemoryContractSurfaceTier, MemoryFormulaVariable,
    MemoryNumericTier, MemoryProviderContract, MemoryRunContext, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, OffloadPolicy, Precision, Quant, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteCudaCapabilityMode,
    RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryFormulaSpec, RouteMemoryLoadRules,
    RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy,
    RouteWindowSequentialOffload, TransformerComponent, WeightsSource,
};

use crate::config::{DEFAULT_FPS, DEFAULT_FRAMES, MODEL_ID};
use candle_gen::gen_core::{MemoryBehaviorFixture, MemoryBehaviorRoute, MemoryMode};

/// The identity of the **q4** cell — the tier this route's evidence campaign named, and the only
/// one it admitted before sc-22737. Retained byte-for-byte so that record keeps its key.
pub const CALIBRATION_FINGERPRINT: &str = "sc-20772-ltx-2-3-candle-q4-i2v-v1";
const STATIC_CALIBRATION_FINGERPRINT: &str = "sc-20772-ltx-2-3-candle-q4-i2v-registry-v1";

/// The tier [`CALIBRATION_FINGERPRINT`] names.
pub const CALIBRATED_TIER: &str = "q4";

/// The packed tiers the Candle LTX-2.3 route can open.
///
/// **q4 and q8, not bf16.** The worker resolves a Candle LTX-2.3 tier subdirectory through
/// `crates/sceneworks-worker/src/video_jobs/candle.rs#candle_ltx_bundle_tier_across_revisions`,
/// which returns `None` for `CandleLtxTier::Bf16` — there is no dense off-Mac tier to open, and the
/// manifest ships LTX-2.3's `bf16` download as `platforms: ["macos"]`. So `ltx_2_3:bf16:candle` is
/// an unrouted (lane, tier) rather than an unmeasured one.
const SHIPPED_PACKED_BITS: [i32; 2] = [4, 8];

/// Artifact-tier label of a Candle LTX-2.3 load, from the tier config's own packed width.
pub fn calibration_tier_label(bits: i32) -> Option<&'static str> {
    match bits {
        4 => Some("q4"),
        8 => Some("q8"),
        _ => None,
    }
}

/// The production calibration identity for one artifact-proven tier.
///
/// ## sc-22737 (epic sc-22723 E1/E4): q8 is a routed cell, and the key is per tier
///
/// Two defects, both in the "no contract at all" direction rather than the false-green one:
///
/// 1. **q8 was refused outright.** `tier_paths` required `spec.quantize == Some(Quant::Q4)` and a
///    4-bit tier config, so a q8 Candle render — which the worker DOES route, see
///    `video_jobs/candle.rs:404` and `candle_ltx_bundle_tier_across_revisions`'s `"q8"` arm — could
///    not build a memory contract at all, and no anchor could name the cell.
/// 2. **The one string it did publish was keyed on the route**, so had q8 been admitted it would
///    have reported the q4 cell's identity and been priced from a 4-bit checkpoint's peaks.
///
/// The tier is proven by the artifact: `tier_paths` reads the tier directory's own
/// `quantize_config.json` and reconciles it against `spec.quantize`, so a crossed request never
/// reaches here.
fn production_calibration_fingerprint(bits: i32) -> Option<String> {
    Some(
        MEMORY_PROFILE
            .fingerprint?
            .render("", calibration_tier_label(bits)?),
    )
}

/// The fingerprint spelling: one route, one key per artifact-proven tier. The calibrated q4 cell is
/// pinned to [`CALIBRATION_FINGERPRINT`], which the template happens to spell identically.
const FINGERPRINTS: gen_core::MemoryFingerprintTable = gen_core::MemoryFingerprintTable {
    template: "sc-20772-ltx-2-3-candle-{tier}-i2v-v1",
    routes: &[(MODEL_ID, "")],
    pins: &[gen_core::MemoryFingerprintPin {
        route: "",
        tier: CALIBRATED_TIER,
        fingerprint: CALIBRATION_FINGERPRINT,
    }],
};
pub const DECODE_OVERLAP: u32 = 64;
pub const DECODE_TILE_EDGES: &[u32] = &[768, 640, 512, 448, 384, 320, 256, 192];
const SHIPPED_GEOMETRIES: &[(u32, u32)] =
    &[(768, 512), (512, 768), (640, 640), (1280, 704), (704, 1280)];
const SHIPPED_FRAMES: &[u32] = &[
    97, 121, 145, 153, 177, 193, 201, 241, 249, 289, 297, 361, 377, 449,
];
const STRENGTH_BITS: u32 = 1.0_f32.to_bits();

fn frame_count_matches_fps(fps: u32, frames: u32) -> bool {
    match fps {
        24 => [97, 145, 193, 241, 289, 361].contains(&frames),
        25 => [97, 153, 201, 249, 297, 377].contains(&frames),
        30 => [121, 177, 241, 297, 361, 449].contains(&frames),
        _ => false,
    }
}

fn reference_axis(width: u32, height: u32) -> String {
    format!("reference:image:{width}x{height}:strength:{STRENGTH_BITS:08x}")
}

fn first_last_axes(width: u32, height: u32) -> [String; 2] {
    [
        format!("keyframe:first:image:{width}x{height}:frame:0:strength:{STRENGTH_BITS:08x}"),
        format!("keyframe:last:image:{width}x{height}:frame:-1:strength:{STRENGTH_BITS:08x}"),
    ]
}
fn extend_clip_axis(frames: u32, width: u32, height: u32) -> String {
    format!(
        "clip:append:frames:{frames}:image:{width}x{height}:frame:0:strength:{STRENGTH_BITS:08x}"
    )
}
fn bridge_clip_axes(frames: u32, width: u32, height: u32) -> [String; 2] {
    [extend_clip_axis(frames, width, height), format!("clip:append:frames:{frames}:image:{width}x{height}:frame:-1:strength:{STRENGTH_BITS:08x}")]
}

/// The ordered replace-person receipt: the masked control clip, then the character contact sheet.
///
/// Two axes rather than one because the carriers are independently variable — the clip's mask mode
/// and blend weight move without changing the reference count, and a fifth reference changes the
/// composite grid without touching the clip. Folding them into one token would let a crossed pair
/// reuse the other's cell. The reference axis names the **composite** the provider actually encodes
/// (see `conditioning::compose_ordered_character_references`), so 1–4 sources at any input size
/// collapse to one target-sized image latent — the count is what changes the grid, not the sizes.
fn replace_person_axes(
    frames: u32,
    width: u32,
    height: u32,
    references: usize,
    masking_strength: f32,
    mode: gen_core::ReplacementMode,
) -> [String; 2] {
    [
        format!(
            "clip:replace:frames:{frames}:image:{width}x{height}:frame:0:mode:{}:mask:{:08x}",
            mode as u8,
            masking_strength.to_bits()
        ),
        format!("reference:sheet:{references}:image:{width}x{height}"),
    ]
}

/// Pull the exact LTX replace-person carrier out of a request: one masked `ControlClip` plus one
/// ordered 1–4 image `MultiReference`, in either order (the generator accepts both).
///
/// Returns the receipt the axes above describe, or `None` when the pair is not exactly that shape.
fn replace_person_receipt(request: &GenerationRequest) -> Option<String> {
    let (clip, images) = match request.conditioning.as_slice() {
        [gen_core::Conditioning::ControlClip { .. }, gen_core::Conditioning::MultiReference { images }]
        | [gen_core::Conditioning::MultiReference { images }, gen_core::Conditioning::ControlClip { .. }] => {
            (request.control_clip()?, images)
        }
        _ => return None,
    };
    let frames = request.frames.unwrap_or(DEFAULT_FRAMES);
    let fitted =
        |image: &gen_core::Image| image.width == request.width && image.height == request.height;
    if clip.frames.len() != frames as usize
        || clip.mask.len() != clip.frames.len()
        || clip.frames.is_empty()
        || clip.start_frame != 0
        || !clip.masking_strength.is_finite()
        || !(0.0..=1.0).contains(&clip.masking_strength)
        || !clip.frames.iter().all(fitted)
        || !clip.mask.iter().all(fitted)
        || !(1..=4).contains(&images.len())
    {
        return None;
    }
    // The composite is the actual VAE input; refusing here keeps a degenerate reference (zero-sized
    // or short buffer) from being admitted and then failing mid-render.
    crate::conditioning::compose_ordered_character_references(
        images,
        request.width,
        request.height,
    )
    .ok()?;
    Some(
        replace_person_axes(
            frames,
            request.width,
            request.height,
            images.len(),
            clip.masking_strength,
            clip.mode,
        )
        .join("+"),
    )
}

/// Does `overlay` spell exactly the two replace-person axes this `geometry` can carry?
///
/// The mask blend weight and the [`gen_core::ReplacementMode`] have no geometry counterpart, so
/// they are checked structurally (a well-formed mode ordinal and a finite `0..=1` blend weight)
/// rather than reconstructed. Everything the geometry *does* fix — frame count, output size, clip
/// start and reference cardinality — is compared exactly.
fn replace_person_overlay_shape_ok(
    overlay: Option<&str>,
    geometry: gen_core::MemoryGeometry,
) -> bool {
    let axes = overlay
        .into_iter()
        .flat_map(|value| value.split('+'))
        .collect::<Vec<_>>();
    let [clip, sheet] = axes.as_slice() else {
        return false;
    };
    if *sheet
        != format!(
            "reference:sheet:{}:image:{}x{}",
            geometry.reference_count, geometry.width, geometry.height
        )
    {
        return false;
    }
    let Some(tail) = clip.strip_prefix(&format!(
        "clip:replace:frames:{}:image:{}x{}:frame:0:mode:",
        geometry.frames, geometry.width, geometry.height
    )) else {
        return false;
    };
    let Some((mode, mask)) = tail.split_once(":mask:") else {
        return false;
    };
    if !matches!(mode, "0" | "1" | "2")
        || mask.len() != 8
        || !mask
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        return false;
    }
    u32::from_str_radix(mask, 16)
        .ok()
        .map(f32::from_bits)
        .is_some_and(|weight| weight.is_finite() && (0.0..=1.0).contains(&weight))
}

fn tier_paths(spec: &LoadSpec) -> gen_core::Result<crate::tier::TierPaths> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated q4 memory admission requires the split q4 directory"
        )));
    };
    if spec.precision != Precision::Bf16 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated q4/q8 memory admission requires bf16 component loading"
        )));
    }
    // sc-22737: q4 AND q8 (see `SHIPPED_PACKED_BITS`). `None` is not admitted — this route has no
    // dense off-Mac tier — and the requested width is reconciled against the tier config below.
    if !matches!(spec.quantize, Some(Quant::Q4) | Some(Quant::Q8))
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || !spec.adapters.is_empty()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: calibrated I2V/first-last admission requires a plain split q4 or q8 tier without load overlays"
        )));
    }
    let gemma = spec.text_encoder.as_ref().map(|source| match source {
        WeightsSource::Dir(path) | WeightsSource::File(path) => path.as_path(),
    });
    let paths = crate::tier::TierPaths::detect(root, gemma).ok_or_else(|| {
        gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: q4 admission requires a split tier with transformer.safetensors and quantize_config.json"
        ))
    })?;
    let config = paths
        .packed_config()
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?;
    // The ARTIFACT decides the tier, and the request must agree with it: a q8 directory asked for
    // as q4 (or the reverse) is a crossed load whose peaks no anchor measured.
    if !SHIPPED_PACKED_BITS.contains(&config.bits)
        || config.group_size as usize != crate::quant::GROUP_SIZE
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: admission requires a released {SHIPPED_PACKED_BITS:?}-bit group-{} tier",
            crate::quant::GROUP_SIZE
        )));
    }
    if spec.quantize.map(|quant| quant.bits()) != Some(config.bits) {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: requested tier {:?} does not match the {}-bit tier on disk",
            spec.quantize, config.bits
        )));
    }
    Ok(paths)
}

fn exact_load_receipt(spec: &LoadSpec) -> gen_core::Result<MemoryAssetFacts> {
    let paths = tier_paths(spec)?;
    // These are the actual mapped component files. Charging stored q4 codes plus their affine
    // grids is deliberately conservative against Candle's GGML repack, never an under-price; the
    // source maps live until the component constructors have completed.
    let bytes = |path: std::path::PathBuf| gen_core::safetensors_path_bytes(path);
    let conditioning =
        bytes(paths.gemma_dir.clone()) + bytes(paths.tier_dir.join("vae_encoder.safetensors"));
    let transformer = bytes(paths.tier_dir.join("transformer.safetensors"))
        + bytes(paths.tier_dir.join("connector.safetensors"))
        + bytes(
            crate::canonical_upsampler_file(&paths.tier_dir)
                .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?,
        );
    let decoder = bytes(paths.tier_dir.join("vae_decoder.safetensors"));
    let base = conditioning
        .checked_add(transformer)
        .and_then(|v| v.checked_add(decoder))
        .ok_or_else(|| {
            gen_core::Error::Msg(format!("{MODEL_ID}: q4 component byte total overflows u64"))
        })?;
    if base == 0 {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: q4 component receipt is empty"
        )));
    }
    Ok(MemoryAssetFacts {
        base_bytes: base,
        conditioning_bytes: conditioning,
        transformer_bytes: transformer,
        decoder_bytes: decoder,
        overlay_bytes: 0,
    })
}

const LTX_2_3_SURFACE_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::DeferredMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Q4,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::DeferredMaterialization,
    },
];
const LTX_2_3_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const LTX_2_3_WINDOW_COMPONENTS: &[TransformerComponent] =
    &[crate::memory_strategy_2_5::TRANSFORMER_WINDOW_COMPONENT];
const LTX_2_3_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::ConditioningTokenCount,
    MemoryFormulaVariable::DecodeTileArea,
];

/// Route-level S+D+A+T memory-contract specification for `ltx_2_3_distilled`.
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(LTX_2_3_SURFACE_SELECTORS),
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
            overlaps: LTX_2_3_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: crate::memory_strategy_2_5::ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: crate::memory_strategy_2_5::TRANSFORMER_WINDOW_SIZES,
            components: LTX_2_3_WINDOW_COMPONENTS,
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
            base_variables: LTX_2_3_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: false,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(STATIC_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::None,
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

/// Snapshot-gated architecture facts for the LTX-2.3 route (epic SC-22657, E2).
///
/// The LTX-2.3 loader does not parse a transformer `config.json`: `lib.rs` builds
/// [`crate::config::AvConfig::ltx_2_3`] directly, so those are the axes read here — reading a
/// config the loader ignores would publish a fact about a model that is not the one loaded. (The
/// LTX-2.5 route in [`crate::memory_strategy_2_5`] *does* read its bundle header, and reads it
/// there.) The latent geometry comes from the crate's own compression constants, the same ones
/// `pipeline::latent_dims` uses to size every latent this provider allocates.
///
/// `patch_size` is deliberately `None`: LTX patchifies inside the causal video autoencoder, not in
/// the DiT. The DiT's `patchify_proj` is a per-token `Linear(128 -> 4096)` applied to the already
/// flattened `[B, S, 128]` latent (`pipeline::flatten_latent`, one token per latent voxel), so the
/// denoiser applies no spatial patch factor at all. The VAE's own `patch_size: 4`
/// ([`crate::config::VideoVaeDeclaration`]) is a pixel-shuffle stage already folded into
/// `SPATIAL_SCALE = 32`; publishing it as the DiT's patch would double-count it.
///
/// A weights-free contract (the registry's sentinel surface, which is not on disk) publishes
/// `MemoryArchitectureFacts::default()`.
fn architecture_facts_from_snapshot(
    _provider_id: &str,
    _root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let video = crate::config::AvConfig::ltx_2_3().video;
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(video.num_heads),
        // Declared by the preset (`inner_dim == num_heads * head_dim` = 4096), not re-derived.
        head_dim: af::declared(video.head_dim),
        transformer_blocks: af::declared(video.num_layers),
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

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

pub(crate) fn validate_load(_provider_id: &'static str, spec: &LoadSpec) -> gen_core::Result<()> {
    tier_paths(spec).map(|_| ())
}

pub(crate) fn runtime_facts(
    _provider_id: &'static str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let bits = resolved_tier_bits(spec)?;
    let fingerprint = production_calibration_fingerprint(bits).ok_or_else(|| {
        gen_core::Error::Unsupported(format!("{MODEL_ID}: unshipped packed width {bits}"))
    })?;
    let facts = exact_load_receipt(spec)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: facts,
        resident_components: Vec::new(),
        replace_resident_components: false,
        include_overlay_variable: None,
        calibration_override: Some(Some(MemoryCalibrationIdentity::new(
            &fingerprint,
            spec.load_shape,
        ))),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: None,
        resolved_quant_override: None,
    })
}

pub fn memory_strategy_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::route_ltx_2_3().memory_contract_for_route(spec)
}

/// The packed width of the tier `spec` resolves, read off the tier directory's own config.
fn resolved_tier_bits(spec: &LoadSpec) -> gen_core::Result<i32> {
    Ok(tier_paths(spec)?
        .packed_config()
        .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?
        .bits)
}

#[cfg(feature = "cuda")]
pub(crate) fn contract_for_loaded(
    spec: &LoadSpec,
) -> gen_core::Result<Option<(MemoryProviderContract, MemoryNumericTier)>> {
    // sc-22737: the tier is the one that was RESOLVED, not a hard-coded `Q4`. `tier_paths` has
    // already reconciled `spec.quantize` against the tier config on disk, so this cannot disagree
    // with the artifact.
    Ok(memory_strategy_contract(spec).ok().map(|contract| {
        (
            contract,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: spec.quantize,
                component_precision_floors: &[],
            },
        )
    }))
}

fn weights_free_behavior_spec(spec: &LoadSpec) -> LoadSpec {
    let mut exact = spec.clone();
    exact.weights = WeightsSource::Dir("registry/ltx-2-3-distilled/q4".into());
    exact.resolved_route = Some(MODEL_ID.to_owned());
    exact.precision = Precision::Bf16;
    exact.quantize = Some(Quant::Q4);
    exact
}

fn validate_weights_free_behavior_spec(spec: &LoadSpec) -> gen_core::Result<()> {
    if spec.resolved_route.as_deref() != Some(MODEL_ID)
        || spec.quantize != Some(Quant::Q4)
        || spec.precision != Precision::Bf16
        || !matches!(spec.weights, WeightsSource::Dir(_))
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || !spec.adapters.is_empty()
        || !spec.components.is_empty()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: registry fixture requires the exact plain q4/bf16 route"
        )));
    }
    Ok(())
}

fn registered_contract_identity(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<()> {
    let expected = if contract.asset_facts == MemoryAssetFacts::default()
        && contract
            .calibration
            .as_ref()
            .is_some_and(|identity| identity.fingerprint == STATIC_CALIBRATION_FINGERPRINT)
    {
        validate_weights_free_behavior_spec(spec)?;
        crate::route_ltx_2_3().weights_free_memory_contract(spec)?
    } else {
        memory_strategy_contract(spec)?
    };
    if expected != *contract {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: caller contract differs from the exact loaded or registry witness"
        )));
    }
    Ok(())
}

fn validate_decode(edge: Option<u32>, overlap: Option<u32>) -> gen_core::Result<()> {
    candle_gen::request_scope::validate_r2_decode_domain(
        MODEL_ID,
        &gen_core::LTX_TILING_LAW,
        DECODE_TILE_EDGES,
        DECODE_OVERLAP,
        edge,
        overlap,
    )
}

fn route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    if context.mode.as_key() == carry::MODE {
        let geometry = context.geometry;
        gen_core::ltx_continuity::LtxCarryGeometry {
            width: geometry.width,
            height: geometry.height,
            frames: geometry.frames as usize,
            // The loader's request validator checks the actual, separately supplied FPS.
            fps: DEFAULT_FPS,
        }
        .validate()?;
        if geometry.batch != 1 || context.use_pid || context.has_phases {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: continuity requires one ordinary two-stage video without PiD or an external phase chain"
            )));
        }
        if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
            validate_decode(
                context.selection.parameters.decode_tile_edge,
                context.selection.parameters.decode_overlap,
            )?;
        }
        return Ok(());
    }
    let i2v = context.mode.as_key() == "image_to_video"
        && context.geometry.reference_count == 1
        && context.has_reference;
    let first_last = context.mode.as_key() == "first_last_frame"
        && context.geometry.reference_count == 2
        && context.has_reference;
    let extend = context.mode.as_key() == "extend_clip"
        && context.geometry.reference_count == 0
        && !context.has_reference;
    let bridge = context.mode.as_key() == "video_bridge"
        && context.geometry.reference_count == 0
        && !context.has_reference;
    let replace_person = context.mode.as_key() == "replace_person"
        && (1..=4).contains(&context.geometry.reference_count)
        && context.has_reference;
    if (!i2v && !first_last && !extend && !bridge && !replace_person)
        || context.use_pid
        || context.has_phases
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: q4 memory admission requires image_to_video/one Reference, \
             first_last_frame/two ordered Keyframes, extend_clip or video_bridge IC-LoRA clips, or \
             replace_person/masked ControlClip + 1-4 ordered MultiReference, without PiD/phases"
        )));
    }
    let geometry = context.geometry;
    if geometry.batch != 1
        || !SHIPPED_GEOMETRIES.contains(&(geometry.width, geometry.height))
        || !SHIPPED_FRAMES.contains(&geometry.frames)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: unsupported q4 I2V/first-last geometry"
        )));
    }
    if replace_person {
        // The clip's blend weight and mask mode are request axes with no geometry counterpart, so
        // admission pins the axis *shape* here and the request scope compares the whole receipt
        // string against this overlay byte-for-byte.
        if !replace_person_overlay_shape_ok(context.overlay.as_deref(), geometry) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: replace_person admission requires the exact masked-clip + ordered \
                 character-sheet receipt"
            )));
        }
    } else {
        let expected_overlay = if i2v {
            reference_axis(geometry.width, geometry.height)
        } else if first_last {
            first_last_axes(geometry.width, geometry.height).join("+")
        } else if extend {
            extend_clip_axis(geometry.frames, geometry.width, geometry.height)
        } else {
            bridge_clip_axes(geometry.frames, geometry.width, geometry.height).join("+")
        };
        if context.overlay.as_deref() != Some(expected_overlay.as_str()) {
            return Err(gen_core::Error::Unsupported(format!(
                "{MODEL_ID}: q4 admission requires the exact fitted ordered conditioning receipt"
            )));
        }
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        validate_decode(
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

/// The Candle LTX-2.3 memory profile (sc-27307): the route gate inside the shared pipeline, the
/// snapshot-gated preset geometry and the fingerprint spelling.
///
/// The registry tier is the spec's requested quantization, the same tier the loaded generator
/// admits at (`contract_for_loaded`, sc-22737). The hand-rolled registry check pinned q4 for every
/// spec, so a q8 production contract — a shipped, fingerprinted cell its loaded generator admits —
/// was refused at registry admission (sc-27307 drift fix). The spec cannot cross the artifact
/// here: [`registered_contract_identity`] runs first and rebuilds the contract from the same spec,
/// whose tier directory reconciles `spec.quantize` against its config, and the weights-free
/// witness requires exactly q4.
const MEMORY_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    tier: gen_core::MemoryProfileTier::Resolved(registered_tier),
    gates: gen_core::MemoryProfileGates::within(profile_route_gate),
    fingerprint: Some(FINGERPRINTS),
    architecture: Some(gen_core::MemoryArchitectureSource::Snapshot(
        architecture_facts_from_snapshot,
    )),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

fn registered_tier(
    spec: &LoadSpec,
    _contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    Ok(numeric_tier(spec.quantize))
}

fn profile_route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    route_gate(contract, context)
}

#[cfg(test)]
pub(crate) fn safety_check(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    safety_check_for_tier(contract, numeric_tier(Some(Quant::Q4)), context)
}

fn numeric_tier(quant: Option<Quant>) -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant,
        component_precision_floors: &[],
    }
}

pub(crate) fn safety_check_for_tier(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    gen_core::standard_safety_check(&MEMORY_PROFILE, contract, context, loaded_tier)
}

fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if let Err(error) = registered_contract_identity(spec, contract) {
        return MemorySafetyDecision::rejected(error);
    }
    gen_core::standard_registered_safety_check(&MEMORY_PROFILE, spec, contract, context)
}

fn validate_admitted_request(
    admitted_mode: &str,
    admitted_overlay: Option<&str>,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    let fitted = |image: &gen_core::Image, strength: f32| {
        image.width == request.width
            && image.height == request.height
            && strength.to_bits() == STRENGTH_BITS
    };
    let exact_conditioning = match admitted_mode {
        "image_to_video" => match request.conditioning.as_slice() {
            [gen_core::Conditioning::Reference { image, strength }] => {
                fitted(image, strength.unwrap_or(1.0))
            }
            _ => false,
        },
        "first_last_frame" => match request.conditioning.as_slice() {
            [gen_core::Conditioning::Keyframe {
                image: first,
                frame_idx: 0,
                strength: first_strength,
            }, gen_core::Conditioning::Keyframe {
                image: last,
                frame_idx: -1,
                strength: last_strength,
            }] => fitted(first, *first_strength) && fitted(last, *last_strength),
            _ => false,
        },
        "extend_clip" => match request.conditioning.as_slice() {
            [gen_core::Conditioning::VideoClip {
                frames,
                frame_idx: 0,
                strength,
            }] if frames.len() == request.frames.unwrap_or(0) as usize && *strength == 1.0 => {
                frames
                    .iter()
                    .all(|image| image.width == request.width && image.height == request.height)
            }
            _ => false,
        },
        "video_bridge" => match request.conditioning.as_slice() {
            [gen_core::Conditioning::VideoClip {
                frames: left,
                frame_idx: 0,
                strength: left_strength,
            }, gen_core::Conditioning::VideoClip {
                frames: right,
                frame_idx: -1,
                strength: right_strength,
            }] if left.len() == request.frames.unwrap_or(0) as usize
                && right.len() == left.len()
                && *left_strength == 1.0
                && *right_strength == 1.0 =>
            {
                left.iter()
                    .chain(right)
                    .all(|image| image.width == request.width && image.height == request.height)
            }
            _ => false,
        },
        // The receipt is rebuilt from the executing request and compared to the admitted
        // overlay, so the mask blend weight, mask mode and reference cardinality cannot change
        // after admission even though the geometry cannot see them.
        "replace_person" => replace_person_receipt(request).as_deref() == admitted_overlay,
        _ => false,
    };
    if !exact_conditioning
        || request.fps.is_none_or(|fps| {
            !frame_count_matches_fps(fps, request.frames.unwrap_or(DEFAULT_FRAMES))
        })
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: request crossed the admitted conditioning/FPS/strength identity"
        )));
    }
    Ok(())
}

pub(crate) fn prepare_execution(
    contract: &MemoryProviderContract,
    loaded_tier: MemoryNumericTier,
    device: Device,
    context: &MemoryRunContext,
    admitted_request: Option<&GenerationRequest>,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if let MemorySafetyDecision::Reject { reason } =
        safety_check_for_tier(contract, loaded_tier, context)
    {
        return Err(gen_core::Error::Unsupported(reason));
    }
    let lifetimes = candle_gen::residency::ComponentLifetimes::from_residency_surface(
        &crate::route_ltx_2_3().structure.residency,
    );
    let admitted_mode = context.mode.as_key().to_owned();
    let admitted_overlay = context.overlay.clone();
    let validate_carry = gen_core_ltx::ltx_continuity::admitted_request_validator(
        MODEL_ID,
        admitted_request,
        DEFAULT_FPS,
    );
    let mut plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        MODEL_ID, device, contract, context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(DEFAULT_FRAMES)
    .with_transformer_blocks(48)?;
    plan.execution = plan
        .execution
        .with_admitted_request_validator(move |request| {
            validate_carry(request)?;
            if admitted_mode == carry::MODE {
                if gen_core_ltx::ltx_continuity::requested_continuity(request).is_none() {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{MODEL_ID}: continuity memory mode requires a native continuity request"
                    )));
                }
                Ok(())
            } else {
                validate_admitted_request(&admitted_mode, admitted_overlay.as_deref(), request)
            }
        });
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
    registered_contract_identity(spec, contract)?;
    gen_core::standard_prepare_execution(
        &MEMORY_PROFILE,
        MODEL_ID,
        spec,
        contract,
        context,
        registered_execution,
    )
}

fn registered_execution(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    prepare_execution(contract, loaded_tier, Device::Cpu, context, None)
}

fn registered_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<MemoryBehaviorFixture>> {
    if !strategy.is_optimized()
        || !matches!(
            contract.capability(strategy).map(|cap| &cap.support),
            Some(MemoryStrategySupport::Implemented)
        )
    {
        return Ok(Vec::new());
    }
    let exact_spec = weights_free_behavior_spec(spec);
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("image_to_video".into()),
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: Some(reference_axis(768, 512)),
        },
    )?;
    context.geometry.width = 768;
    context.geometry.height = 512;
    context.geometry.frames = 153;
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request.width = 768;
    fixture.request.height = 512;
    fixture.request.frames = Some(153);
    fixture.request.fps = Some(25);
    fixture.request.conditioning = vec![gen_core::Conditioning::Reference {
        image: gen_core::Image {
            width: 768,
            height: 512,
            pixels: vec![0; 768 * 512 * 3],
        },
        strength: Some(1.0),
    }];
    let mut first_last_context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("first_last_frame".into()),
            reference_count: 2,
            use_pid: false,
            has_phases: false,
            overlay: Some(first_last_axes(768, 512).join("+")),
        },
    )?;
    first_last_context.geometry.width = 768;
    first_last_context.geometry.height = 512;
    first_last_context.geometry.frames = 153;
    let mut first_last = MemoryBehaviorFixture::new(first_last_context);
    first_last.request.width = 768;
    first_last.request.height = 512;
    first_last.request.frames = Some(153);
    first_last.request.fps = Some(25);
    first_last.request.conditioning = vec![
        gen_core::Conditioning::Keyframe {
            image: gen_core::Image {
                width: 768,
                height: 512,
                pixels: vec![0; 768 * 512 * 3],
            },
            frame_idx: 0,
            strength: 1.0,
        },
        gen_core::Conditioning::Keyframe {
            image: gen_core::Image {
                width: 768,
                height: 512,
                pixels: vec![0; 768 * 512 * 3],
            },
            frame_idx: -1,
            strength: 1.0,
        },
    ];
    let _ = spec;
    let mut extend_context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("extend_clip".into()),
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: Some(extend_clip_axis(153, 768, 512)),
        },
    )?;
    extend_context.geometry.width = 768;
    extend_context.geometry.height = 512;
    extend_context.geometry.frames = 153;
    let mut extend = MemoryBehaviorFixture::new(extend_context);
    extend.request.width = 768;
    extend.request.height = 512;
    extend.request.frames = Some(153);
    extend.request.fps = Some(25);
    extend.request.conditioning = vec![gen_core::Conditioning::VideoClip {
        frames: vec![
            gen_core::Image {
                width: 768,
                height: 512,
                pixels: vec![0; 768 * 512 * 3]
            };
            153
        ],
        frame_idx: 0,
        strength: 1.0,
    }];
    let mut bridge_context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("video_bridge".into()),
            reference_count: 0,
            use_pid: false,
            has_phases: false,
            overlay: Some(bridge_clip_axes(153, 768, 512).join("+")),
        },
    )?;
    bridge_context.geometry.width = 768;
    bridge_context.geometry.height = 512;
    bridge_context.geometry.frames = 153;
    let mut bridge = MemoryBehaviorFixture::new(bridge_context);
    bridge.request.width = 768;
    bridge.request.height = 512;
    bridge.request.frames = Some(153);
    bridge.request.fps = Some(25);
    let clip = vec![
        gen_core::Image {
            width: 768,
            height: 512,
            pixels: vec![0; 768 * 512 * 3]
        };
        153
    ];
    bridge.request.conditioning = vec![
        gen_core::Conditioning::VideoClip {
            frames: clip.clone(),
            frame_idx: 0,
            strength: 1.0,
        },
        gen_core::Conditioning::VideoClip {
            frames: clip,
            frame_idx: -1,
            strength: 1.0,
        },
    ];
    let replace_references = 2_usize;
    let replace_mask = 1.0_f32;
    let replace_mode = gen_core::ReplacementMode::FullPersonKeepOutfit;
    let mut replace_context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        MemoryNumericTier {
            precision: Precision::Bf16,
            quant: Some(Quant::Q4),
            component_precision_floors: &[],
        },
        MemoryBehaviorRoute {
            mode: MemoryMode::Other("replace_person".into()),
            reference_count: replace_references as u32,
            use_pid: false,
            has_phases: false,
            overlay: Some(
                replace_person_axes(
                    153,
                    768,
                    512,
                    replace_references,
                    replace_mask,
                    replace_mode,
                )
                .join("+"),
            ),
        },
    )?;
    replace_context.geometry.width = 768;
    replace_context.geometry.height = 512;
    replace_context.geometry.frames = 153;
    let mut replace_person = MemoryBehaviorFixture::new(replace_context);
    replace_person.request.width = 768;
    replace_person.request.height = 512;
    replace_person.request.frames = Some(153);
    replace_person.request.fps = Some(25);
    let plate = gen_core::Image {
        width: 768,
        height: 512,
        pixels: vec![0; 768 * 512 * 3],
    };
    replace_person.request.conditioning = vec![
        gen_core::Conditioning::ControlClip {
            frames: vec![plate.clone(); 153],
            mask: vec![plate.clone(); 153],
            masking_strength: replace_mask,
            start_frame: 0,
            mode: replace_mode,
        },
        gen_core::Conditioning::MultiReference {
            images: vec![plate; replace_references],
        },
    ];
    Ok(vec![fixture, first_last, extend, bridge, replace_person]
        .into_iter()
        .map(|fixture| fixture.with_load_spec(exact_spec.clone()))
        .collect())
}

// Keep the closure spelling aligned with the MLX registration. The conversion is a no-op on this
// backend today but makes the cross-backend registration gate compare the same adapter boundary.
#[allow(clippy::useless_conversion)]
pub(crate) const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: crate::MODEL_ID,
    contract: |spec| memory_strategy_contract(spec).map_err(Into::into),
    safety_check: registered_safety_check,
};
pub(crate) const fn memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: |spec, contract, context| {
            registered_prepare_execution(spec, contract, context)
        },
    }
}

pub(crate) fn selected_decode_cap(
    request: &GenerationRequest,
) -> candle_gen::Result<Option<(u32, u32)>> {
    let Some(memory) = request.memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(candle_gen::CandleError::Msg(format!(
                "{MODEL_ID}: decode parameters supplied without bounded decode"
            )));
        }
        return Ok(None);
    }
    validate_decode(memory.decode_tile_edge, memory.decode_overlap)
        .map_err(|error| candle_gen::CandleError::Msg(error.to_string()))?;
    Ok(Some((
        memory.decode_tile_edge.expect("validated"),
        memory.decode_overlap.expect("validated"),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        MemoryBehaviorRoute, MemoryMode, MemoryRunOutcome, MemoryStrategyParameters,
    };

    fn fixture_spec() -> LoadSpec {
        let mut spec = LoadSpec::new(WeightsSource::Dir("/weights/ltx/q4".into()));
        spec.quantize = Some(Quant::Q4);
        spec
    }

    fn weights_free_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
        crate::route_ltx_2_3().weights_free_memory_contract(spec)
    }

    #[test]
    fn calibrated_execution_rejects_zero_fps_before_installing_controls() {
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let contract = weights_free_contract(&generic).unwrap();
        let fixture = registered_valid_fixtures(&generic, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .next()
            .expect("the calibrated LTX fixture");
        let exact = fixture
            .load_spec
            .as_ref()
            .expect("the provider-owned calibrated load spec");
        let mut handle = (memory_execution().prepare_execution)(exact, &contract, &fixture.context)
            .unwrap()
            .expect("the calibrated LTX execution handle");
        let mut exec_zero_fps = GenerationRequest {
            fps: Some(0),
            ..fixture.request.clone()
        };
        let error = handle
            .apply_to_request(&mut exec_zero_fps)
            .expect_err("calibrated Candle LTX admission must reject zero fps");
        assert!(
            matches!(error, gen_core::Error::Unsupported(_)),
            "got: {error:?}"
        );
        assert!(error
            .to_string()
            .contains("conditioning/FPS/strength identity"));
        assert_eq!(exec_zero_fps.memory, None);
        let mut valid_req = fixture.request.clone();
        handle.apply_to_request(&mut valid_req).unwrap();
        assert!(valid_req.memory.is_some());
        handle.finish(MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn immutable_candle_ltx_admission_binds_added_resized_and_removed_capture() {
        use gen_core::ltx_continuity::{LtxCarryCapture, LtxCarrySink, LtxContinuity};

        let spec = fixture_spec();
        let contract = weights_free_contract(&spec).unwrap();
        let tier = numeric_tier(spec.quantize);
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedDecode,
            tier,
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("image_to_video".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: Some(reference_axis(768, 512)),
            },
        )
        .unwrap();
        context.geometry.width = 768;
        context.geometry.height = 512;
        context.geometry.frames = 153;
        let prepare = |request: &GenerationRequest| {
            prepare_execution(&contract, tier, Device::Cpu, &context, Some(request))
                .unwrap()
                .unwrap()
        };
        let assert_carry_refusal = |error: gen_core::Error| {
            assert!(matches!(error, gen_core::Error::Unsupported(_)));
            assert!(
                error
                    .to_string()
                    .contains("changed its admitted continuity"),
                "{error}"
            );
        };
        let mut ordinary = GenerationRequest {
            width: 768,
            height: 512,
            frames: Some(153),
            fps: Some(25),
            conditioning: vec![gen_core::Conditioning::Reference {
                image: gen_core::Image {
                    width: 768,
                    height: 512,
                    pixels: vec![0; 768 * 512 * 3],
                },
                strength: Some(1.0),
            }],
            ..Default::default()
        };
        let mut handle = prepare(&ordinary);
        handle.apply_to_request(&mut ordinary).unwrap();
        let immutable_ordinary = handle.execution().clone();
        drop(handle);
        immutable_ordinary
            .validate_admitted_request(&ordinary)
            .unwrap();

        let mut with_capture = ordinary.clone();
        with_capture.extensions.ltx_mut().continuity = Some(LtxContinuity {
            capture: Some(LtxCarryCapture {
                tail_frames: 17,
                head_frames: None,
                sink: LtxCarrySink::new(|_| panic!("admission cannot publish")),
            }),
            ..Default::default()
        });
        assert_carry_refusal(
            immutable_ordinary
                .validate_admitted_request(&with_capture)
                .unwrap_err(),
        );

        let mut handle = prepare(&with_capture);
        handle.apply_to_request(&mut with_capture).unwrap();
        let immutable_carry = handle.execution().clone();
        drop(handle);
        immutable_carry
            .validate_admitted_request(&with_capture.clone())
            .unwrap();

        let mut enlarged = with_capture.clone();
        enlarged
            .extensions
            .ltx_mut()
            .continuity
            .as_mut()
            .unwrap()
            .capture
            .as_mut()
            .unwrap()
            .tail_frames = 25;
        let mut muted = with_capture.clone();
        muted.video_mode = Some("no_audio".into());
        for changed in [enlarged, ordinary, muted] {
            assert_carry_refusal(
                immutable_carry
                    .validate_admitted_request(&changed)
                    .unwrap_err(),
            );
        }
    }

    /// AC (epic SC-22657, E2): the LTX-2.3 contract publishes the architecture axes of the config
    /// the loader actually instantiates, and the weights-free surface publishes none of them.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(tmp.path().to_path_buf()));
        let contract = crate::route_ltx_2_3()
            .derive_memory_contract_with_overrides(
                &spec,
                gen_core::RouteMemoryDerivationMode::Production,
                RouteMemoryRuntimeFacts {
                    calibration_override: Some(Some(MemoryCalibrationIdentity::new(
                        CALIBRATION_FINGERPRINT,
                        spec.load_shape,
                    ))),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // `AvConfig::ltx_2_3().video`: 32 heads x 128 = inner dim 4096, 48 layers.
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

        // The registry fixture's weights path is a sentinel that is not on disk.
        let weights_free =
            weights_free_contract(&LoadSpec::new(WeightsSource::Dir("/nonexistent".into())))
                .unwrap();
        assert!(weights_free.architecture_facts.is_empty());
    }

    // ------------------------------------------------------------------------------------------
    // sc-22737 (epic sc-22723 E1/E4): the Candle LTX-2.3 route admits q4 AND q8, and keys its
    // identity on the tier the artifact carries.
    // ------------------------------------------------------------------------------------------

    /// A split tier directory: the two files `TierPaths::detect` gates on, the component files
    /// `exact_load_receipt` sizes, and a real `quantize_config.json` at `bits`.
    fn ltx_candle_tier_dir(bits: i32) -> tempfile::TempDir {
        let snapshot = tempfile::tempdir().unwrap();
        let tier = snapshot.path().join(if bits == 4 { "q4" } else { "q8" });
        std::fs::create_dir_all(&tier).unwrap();
        std::fs::create_dir_all(snapshot.path().join("gemma")).unwrap();
        for name in [
            "transformer.safetensors",
            "connector.safetensors",
            "vae_decoder.safetensors",
            "vae_encoder.safetensors",
            "upsampler.safetensors",
        ] {
            // The lazy public loader inspects headers for a model-version declaration.
            std::fs::write(
                tier.join(name),
                [2_u64.to_le_bytes().as_slice(), b"{}"].concat(),
            )
            .unwrap();
            let file = std::fs::OpenOptions::new()
                .write(true)
                .open(tier.join(name))
                .unwrap();
            file.set_len(1024).unwrap();
        }
        std::fs::write(
            tier.join("quantize_config.json"),
            format!(
                "{{\"quantization\":{{\"bits\":{bits},\"group_size\":{}}}}}",
                crate::quant::GROUP_SIZE
            ),
        )
        .unwrap();
        snapshot
    }

    fn ltx_candle_tier_spec(snapshot: &std::path::Path, bits: i32) -> LoadSpec {
        LoadSpec::new(WeightsSource::Dir(snapshot.join(if bits == 4 {
            "q4"
        } else {
            "q8"
        })))
        .with_quant(if bits == 4 { Quant::Q4 } else { Quant::Q8 })
    }

    /// **q8 is a routed cell.** It could not build a memory contract at all before sc-22737, so no
    /// anchor could name it — and q4 keeps its retained key.
    #[test]
    fn both_routed_candle_tiers_build_a_contract_with_their_own_identity() {
        let mut seen = std::collections::BTreeSet::new();
        for bits in SHIPPED_PACKED_BITS {
            let snapshot = ltx_candle_tier_dir(bits);
            let spec = ltx_candle_tier_spec(snapshot.path(), bits);
            let identity = memory_strategy_contract(&spec)
                .unwrap_or_else(|error| panic!("q{bits} must build a contract: {error}"))
                .calibration
                .expect("a routed tier publishes an identity")
                .fingerprint;
            assert!(seen.insert(identity.clone()), "q{bits} reuses {identity}");
            assert_ne!(identity, STATIC_CALIBRATION_FINGERPRINT);
        }
        assert_eq!(seen.len(), 2);

        let q4 = ltx_candle_tier_dir(4);
        assert_eq!(
            memory_strategy_contract(&ltx_candle_tier_spec(q4.path(), 4))
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint,
            CALIBRATION_FINGERPRINT,
            "the measured q4 cell keeps its retained key"
        );
        let q8 = ltx_candle_tier_dir(8);
        assert_eq!(
            memory_strategy_contract(&ltx_candle_tier_spec(q8.path(), 8))
                .unwrap()
                .calibration
                .unwrap()
                .fingerprint,
            "sc-20772-ltx-2-3-candle-q8-i2v-v1"
        );
    }

    #[test]
    fn loaded_generator_admits_its_q4_or_q8_tier_and_rejects_a_crossed_tier() {
        use gen_core::Generator;
        for bits in SHIPPED_PACKED_BITS {
            let snapshot = ltx_candle_tier_dir(bits);
            let spec = ltx_candle_tier_spec(snapshot.path(), bits);
            let contract = memory_strategy_contract(&spec).unwrap();
            // Exercise the public metadata loader too: it previously rejected q8 before
            // constructing the generator. No tensor materialization is needed here.
            let loaded = crate::load(&spec).unwrap();
            assert!(loaded
                .descriptor()
                .capabilities
                .supported_quants
                .contains(&spec.quantize.unwrap()));
            let crossed = spec
                .clone()
                .with_quant(if bits == 4 { Quant::Q8 } else { Quant::Q4 });
            assert!(crate::load(&crossed).is_err());
            let tier = numeric_tier(spec.quantize);
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::Resident,
                tier,
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("image_to_video".into()),
                    reference_count: 1,
                    use_pid: false,
                    has_phases: false,
                    overlay: Some(reference_axis(768, 512)),
                },
            )
            .unwrap();
            context.geometry.width = 768;
            context.geometry.height = 512;
            context.geometry.frames = 97;
            let generator = crate::LtxGenerator {
                descriptor: crate::descriptor(),
                load_spec: spec.clone(),
                carry_weights: std::sync::Mutex::new(None),
                root: snapshot.path().to_owned(),
                device: Device::Cpu,
                gemma_override: None,
                upsampler_override: None,
                adapters: vec![],
                offload_policy: gen_core::OffloadPolicy::Resident,
                memory_strategy: Some(contract),
                memory_tier: Some(tier),
                components: std::sync::Mutex::new(None),
            };
            assert!(matches!(
                generator.memory_strategy_safety_check(&context),
                MemorySafetyDecision::Accept
            ));
            let mut request = GenerationRequest {
                width: 768,
                height: 512,
                frames: Some(97),
                fps: Some(24),
                conditioning: vec![gen_core::Conditioning::Reference {
                    image: gen_core::Image {
                        width: 768,
                        height: 512,
                        pixels: vec![0; 768 * 512 * 3],
                    },
                    strength: None,
                }],
                ..Default::default()
            };
            let mut handle = generator
                .prepare_memory_execution(&request, &context, None)
                .unwrap()
                .unwrap();
            handle.apply_to_request(&mut request).unwrap();
            request.conditioning.clear();
            assert!(handle.apply_to_request(&mut request).is_err());
            drop(handle);
            context.selection.tier.quant = Some(if bits == 4 { Quant::Q8 } else { Quant::Q4 });
            assert!(matches!(
                generator.memory_strategy_safety_check(&context),
                MemorySafetyDecision::Reject { .. }
            ));
            assert!(generator
                .prepare_memory_execution(&request, &context, None)
                .is_err());
        }
    }

    /// sc-27307: registry admission decides exactly as the loaded generator does. The hand-rolled
    /// registry check pinned q4, so the q8 cell's own context was refused here while its loaded
    /// generator admitted it.
    #[test]
    fn registry_admits_the_tier_its_loaded_generator_admits() {
        for bits in SHIPPED_PACKED_BITS {
            let snapshot = ltx_candle_tier_dir(bits);
            let spec = ltx_candle_tier_spec(snapshot.path(), bits);
            let contract = memory_strategy_contract(&spec).unwrap();
            let tier = numeric_tier(spec.quantize);
            let mut context = gen_core::standard_memory_behavior_context(
                &contract,
                MemoryStrategy::Resident,
                tier,
                MemoryBehaviorRoute {
                    mode: MemoryMode::Other("image_to_video".into()),
                    reference_count: 1,
                    use_pid: false,
                    has_phases: false,
                    overlay: Some(reference_axis(768, 512)),
                },
            )
            .unwrap();
            context.geometry.width = 768;
            context.geometry.height = 512;
            context.geometry.frames = 97;
            assert_eq!(
                registered_safety_check(&spec, &contract, &context),
                safety_check_for_tier(&contract, tier, &context),
                "{bits}-bit"
            );
            assert_eq!(
                registered_safety_check(&spec, &contract, &context),
                MemorySafetyDecision::Accept,
                "{bits}-bit"
            );
            context.selection.tier.quant = Some(if bits == 4 { Quant::Q8 } else { Quant::Q4 });
            assert!(matches!(
                registered_safety_check(&spec, &contract, &context),
                MemorySafetyDecision::Reject { .. }
            ));
        }
    }

    /// **The artifact decides.** A q8 tier asked for as q4 is refused rather than published under
    /// the q4 key, and bf16 is not a Candle cell at all — the worker resolves no dense off-Mac tier
    /// (`video_jobs/candle.rs#candle_ltx_bundle_tier_across_revisions` returns `None` for `Bf16`).
    #[test]
    fn a_crossed_or_dense_candle_tier_is_refused() {
        let snapshot = ltx_candle_tier_dir(8);
        let crossed =
            LoadSpec::new(WeightsSource::Dir(snapshot.path().join("q8"))).with_quant(Quant::Q4);
        let error = memory_strategy_contract(&crossed).unwrap_err().to_string();
        assert!(
            error.contains("does not match the 8-bit tier on disk"),
            "{error}"
        );

        // No `quantize` at all is the dense request this route cannot serve.
        let dense = LoadSpec::new(WeightsSource::Dir(snapshot.path().join("q8")));
        assert!(memory_strategy_contract(&dense).is_err());
        assert!(production_calibration_fingerprint(16).is_none());
    }

    #[test]
    fn catalog_fixture_normalizes_and_binds_the_exact_q4_route() {
        let generic = LoadSpec::new(WeightsSource::Dir("/nonexistent".into()));
        let contract = weights_free_contract(&generic).unwrap();
        let fixture = registered_valid_fixtures(&generic, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .next()
            .unwrap();
        let exact = fixture
            .load_spec
            .as_ref()
            .expect("provider-owned load spec");
        assert_eq!(exact.resolved_route.as_deref(), Some(MODEL_ID));
        assert_eq!(exact.quantize, Some(Quant::Q4));
        assert_eq!(exact.load_shape, LoadShape::EagerMaterialization);
        assert!(matches!(
            registered_safety_check(exact, &contract, &fixture.context),
            MemorySafetyDecision::Accept
        ));
        assert!(matches!(
            registered_safety_check(&generic, &contract, &fixture.context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn q4_i2v_contract_publishes_all_executable_rungs() {
        let eager_contract = weights_free_contract(&fixture_spec()).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&eager_contract).unwrap();
        for rung in [
            MemoryStrategy::Resident,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
        ] {
            assert_eq!(
                eager_contract.capability(rung).unwrap().support,
                MemoryStrategySupport::Implemented,
                "eager resident rung {rung:?}"
            );
        }
        for rung in [
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                eager_contract.capability(rung).unwrap().support,
                MemoryStrategySupport::Missing,
                "eager resident rung {rung:?}"
            );
        }

        let deferred_seq = fixture_spec()
            .with_offload_policy(OffloadPolicy::Sequential)
            .with_load_shape(LoadShape::DeferredMaterialization);
        let full_contract = weights_free_contract(&deferred_seq).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&full_contract).unwrap();
        for rung in [
            MemoryStrategy::Resident,
            MemoryStrategy::StagedResidency,
            MemoryStrategy::BoundedDecode,
            MemoryStrategy::BoundedAttention,
            MemoryStrategy::BoundedTransformerResidency,
        ] {
            assert_eq!(
                full_contract.capability(rung).unwrap().support,
                MemoryStrategySupport::Implemented,
                "deferred sequential rung {rung:?}"
            );
        }
        assert_eq!(
            full_contract
                .capability(MemoryStrategy::BoundedDecode)
                .unwrap()
                .parameters
                .decode_tile_edges,
            DECODE_TILE_EDGES
        );
    }

    #[test]
    fn i2v_identity_and_decode_mutations_fail_closed() {
        let contract = weights_free_contract(&fixture_spec()).unwrap();
        let mut context = gen_core::standard_memory_behavior_context(
            &contract,
            MemoryStrategy::BoundedDecode,
            MemoryNumericTier {
                precision: Precision::Bf16,
                quant: Some(Quant::Q4),
                component_precision_floors: &[],
            },
            MemoryBehaviorRoute {
                mode: MemoryMode::Other("image_to_video".into()),
                reference_count: 1,
                use_pid: false,
                has_phases: false,
                overlay: Some(reference_axis(768, 512)),
            },
        )
        .unwrap();
        context.geometry.width = 768;
        context.geometry.height = 512;
        context.geometry.frames = 153;
        assert!(matches!(
            safety_check(&contract, &context),
            MemorySafetyDecision::Accept
        ));
        context.overlay = Some(reference_axis(512, 768));
        assert!(matches!(
            safety_check(&contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
        context.overlay = Some(reference_axis(768, 512));
        context.selection.parameters = MemoryStrategyParameters {
            decode_tile_edge: Some(511),
            decode_overlap: Some(DECODE_OVERLAP),
            ..Default::default()
        };
        assert!(matches!(
            safety_check(&contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    #[test]
    fn first_last_fixture_binds_ordered_two_keyframe_identity() {
        let spec = fixture_spec();
        let contract = weights_free_contract(&spec).unwrap();
        let fixture = registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .find(|fixture| fixture.context.mode.as_key() == "first_last_frame")
            .unwrap();
        assert!(matches!(
            safety_check(&contract, &fixture.context),
            MemorySafetyDecision::Accept
        ));
        let mut handle = (memory_execution().prepare_execution)(
            fixture.load_spec.as_ref().unwrap(),
            &contract,
            &fixture.context,
        )
        .unwrap()
        .unwrap();
        let mut request = fixture.request.clone();
        handle.apply_to_request(&mut request).unwrap();

        let mut crossed = fixture.request;
        crossed.conditioning.swap(0, 1);
        let error = handle
            .apply_to_request(&mut crossed)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("conditioning/FPS/strength identity"),
            "{error}"
        );
        assert_eq!(crossed.memory, None);
    }

    #[test]
    fn bridge_fixture_binds_ordered_two_clip_identity() {
        let spec = fixture_spec();
        let contract = weights_free_contract(&spec).unwrap();
        let fixture = registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .find(|fixture| fixture.context.mode.as_key() == "video_bridge")
            .unwrap();
        assert!(matches!(
            safety_check(&contract, &fixture.context),
            MemorySafetyDecision::Accept
        ));
        let mut handle = (memory_execution().prepare_execution)(
            fixture.load_spec.as_ref().unwrap(),
            &contract,
            &fixture.context,
        )
        .unwrap()
        .unwrap();
        let mut accepted = fixture.request.clone();
        handle.apply_to_request(&mut accepted).unwrap();

        let mut crossed = fixture.request;
        crossed.conditioning.swap(0, 1);
        let error = handle
            .apply_to_request(&mut crossed)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("conditioning/FPS/strength identity"),
            "{error}"
        );
        assert_eq!(crossed.memory, None);
    }

    /// sc-20799: `replace_person` is implemented and advertised by this provider's generator, so it
    /// must also be admissible. It previously fell through the admitted request check and made the
    /// mode unreachable behind an admitted memory rung.
    #[test]
    fn replace_person_fixture_binds_the_masked_clip_and_character_sheet_identity() {
        let spec = fixture_spec();
        let contract = weights_free_contract(&spec).unwrap();
        let fixture = registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .find(|fixture| fixture.context.mode.as_key() == "replace_person")
            .expect("replace_person ships a behavior fixture");
        assert!(matches!(
            safety_check(&contract, &fixture.context),
            MemorySafetyDecision::Accept
        ));
        assert_eq!(fixture.context.geometry.reference_count, 2);
        assert!(fixture.context.has_reference);
        // The shared execution plan compares this against the admitted geometry; if the two
        // counters disagreed the mode would be unreachable no matter what the arms below accept.
        assert_eq!(
            fixture.request.memory_reference_count(),
            fixture.context.geometry.reference_count
        );

        let mut handle = (memory_execution().prepare_execution)(
            fixture.load_spec.as_ref().unwrap(),
            &contract,
            &fixture.context,
        )
        .unwrap()
        .unwrap();
        let mut handle_accepted = fixture.request.clone();
        handle.apply_to_request(&mut handle_accepted).unwrap();
        assert!(handle_accepted.memory.is_some());
        // The carrier order is free (the generator accepts either), so swapping must NOT be the
        // thing that fails — the crossed axes below must be.
        let mut handle_swapped = fixture.request.clone();
        handle_swapped.conditioning.swap(0, 1);
        handle.apply_to_request(&mut handle_swapped).unwrap();
        for (label, cross) in [
            (
                "reference cardinality",
                Box::new(|request: &mut GenerationRequest| {
                    if let gen_core::Conditioning::MultiReference { images } =
                        &mut request.conditioning[1]
                    {
                        images.push(images[0].clone());
                    }
                }) as Box<dyn Fn(&mut GenerationRequest)>,
            ),
            (
                "mask blend weight",
                Box::new(|request: &mut GenerationRequest| {
                    if let gen_core::Conditioning::ControlClip {
                        masking_strength, ..
                    } = &mut request.conditioning[0]
                    {
                        *masking_strength = 0.5;
                    }
                }),
            ),
            (
                "replacement mode",
                Box::new(|request: &mut GenerationRequest| {
                    if let gen_core::Conditioning::ControlClip { mode, .. } =
                        &mut request.conditioning[0]
                    {
                        *mode = gen_core::ReplacementMode::FaceOnly;
                    }
                }),
            ),
            (
                "clip start frame",
                Box::new(|request: &mut GenerationRequest| {
                    if let gen_core::Conditioning::ControlClip { start_frame, .. } =
                        &mut request.conditioning[0]
                    {
                        *start_frame = 1;
                    }
                }),
            ),
        ] {
            let mut crossed = fixture.request.clone();
            cross(&mut crossed);
            let error = handle
                .apply_to_request(&mut crossed)
                .unwrap_err()
                .to_string();
            let expected = if label == "reference cardinality" {
                "does not fit admitted"
            } else {
                "conditioning/FPS/strength identity"
            };
            assert!(
                error.contains(expected),
                "crossing the {label} must not be admitted: {error}"
            );
            assert_eq!(crossed.memory, None, "{label}");
        }
        handle.finish(MemoryRunOutcome::Complete).unwrap();
    }

    #[test]
    fn replace_person_admission_refuses_a_crossed_or_missing_receipt() {
        let spec = fixture_spec();
        let contract = weights_free_contract(&spec).unwrap();
        let fixture = registered_valid_fixtures(&spec, &contract, MemoryStrategy::BoundedDecode)
            .unwrap()
            .into_iter()
            .find(|fixture| fixture.context.mode.as_key() == "replace_person")
            .unwrap();
        let geometry = fixture.context.geometry;
        assert!(replace_person_overlay_shape_ok(
            fixture.context.overlay.as_deref(),
            geometry
        ));
        for crossed in [
            None,
            Some(String::new()),
            // One axis only.
            Some(
                fixture
                    .context
                    .overlay
                    .as_deref()
                    .unwrap()
                    .split('+')
                    .next()
                    .unwrap()
                    .to_owned(),
            ),
            // A sheet that claims a different cardinality than the admitted geometry.
            Some(format!(
                "clip:replace:frames:{}:image:{}x{}:frame:0:mode:1:mask:{:08x}+reference:sheet:3:image:{}x{}",
                geometry.frames,
                geometry.width,
                geometry.height,
                1.0_f32.to_bits(),
                geometry.width,
                geometry.height
            )),
            // An out-of-range mask blend weight.
            Some(format!(
                "clip:replace:frames:{}:image:{}x{}:frame:0:mode:1:mask:{:08x}+reference:sheet:2:image:{}x{}",
                geometry.frames,
                geometry.width,
                geometry.height,
                2.0_f32.to_bits(),
                geometry.width,
                geometry.height
            )),
            // An undeclared replacement mode ordinal.
            Some(format!(
                "clip:replace:frames:{}:image:{}x{}:frame:0:mode:9:mask:{:08x}+reference:sheet:2:image:{}x{}",
                geometry.frames,
                geometry.width,
                geometry.height,
                1.0_f32.to_bits(),
                geometry.width,
                geometry.height
            )),
        ] {
            let mut context = fixture.context.clone();
            context.overlay = crossed.clone();
            assert!(
                !replace_person_overlay_shape_ok(context.overlay.as_deref(), geometry),
                "{crossed:?} must not pass the receipt shape gate"
            );
            assert!(
                matches!(
                    safety_check(&contract, &context),
                    MemorySafetyDecision::Reject { .. }
                ),
                "{crossed:?} must not be admitted"
            );
        }
    }
}

#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    /// sc-27307: every production calibration fingerprint this lane publishes, pinned byte for byte
    /// before the spelling moved into a `MemoryFingerprintTable`.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        assert_eq!(
            production_calibration_fingerprint(4).as_deref(),
            Some("sc-20772-ltx-2-3-candle-q4-i2v-v1")
        );
        assert_eq!(
            production_calibration_fingerprint(8).as_deref(),
            Some("sc-20772-ltx-2-3-candle-q8-i2v-v1")
        );
        for bits in [0, 2, 3, 6, 16] {
            assert_eq!(production_calibration_fingerprint(bits), None, "{bits}");
        }
    }
}
