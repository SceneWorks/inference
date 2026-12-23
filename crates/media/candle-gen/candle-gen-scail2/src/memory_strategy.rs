//! Exact Resident-only Candle/CUDA memory contract for public SCAIL-2 character animation.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::snapshot_source::{SceneWorksSnapshot, TierSources};
use candle_gen::gen_core::{
    self, AdapterKind, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts,
    MemoryCalibrationIdentity, MemoryFormulaVariable, MemoryNumericTier, MemoryProviderContract,
    MemoryRunContext, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport,
    MemoryStructuralResidentEvidence, Precision, Quant, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteCudaCapabilityMode,
    RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, WeightsSource, MEMORY_STRUCTURAL_RESIDENT_EVIDENCE_ABI,
};
use sha2::{Digest, Sha256};

pub const PROVIDER_ID: &str = crate::pipeline::MODEL_ID;
pub const CANONICAL_REPOSITORY: &str = "SceneWorks/scail2-mlx";
pub const CANONICAL_REVISION: &str = "ce88cfdb1008f395e9c820e525e6db7b6695f7b3";
/// Every exact identity a SCAIL-2 tier root may be bound to: the canonical MLX re-host at any
/// tier, and its published Candle-native GGML twin at q4/q8 (SW-7285), which SceneWorks resolves
/// on Windows/Linux. Exact repository + revision; nothing else is admitted.
pub const CANONICAL_SOURCES: TierSources = TierSources::with_candle_twin(
    SceneWorksSnapshot::new("scail2-mlx", CANONICAL_REVISION),
    SceneWorksSnapshot::new("scail2-candle", "b091ec1e6b8e528b55707d4dc88c4f49a4c1ae6e"),
);
pub const PUBLIC_BUCKETS: &[(u32, u32)] = &[(832, 480), (480, 832), (1280, 704), (704, 1280)];
pub const PUBLIC_FRAMES: &[u32] = &[45, 61, 77];
/// Domain separator for the provider-side animation-carrier content digest.
const CARRIER_DIGEST_DOMAIN: &str = "scail2-candle-carrier-v1";

/// Backend token for every identity and receipt this module mints (sc-22736).
///
/// It is load-bearing for a reason peculiar to SCAIL-2: the manifest ships **one** repository
/// (`SceneWorks/scail2-mlx`) to both lanes, so the MLX and Candle providers seal receipts over
/// *byte-identical* bf16 roots. Without this token the two lanes' `receipt_sha256` collide and a
/// measurement taken on one lane reads as evidence for the other, even though the two
/// routes hold and compute the DiT differently.
const CALIBRATION_BACKEND: &str = "candle";

/// Eager captures keep their retained identity; deferred loads publish their own composition.
fn calibration_load_composition(shape: LoadShape) -> &'static str {
    match shape {
        LoadShape::EagerMaterialization => "resident-eager",
        LoadShape::DeferredMaterialization => "deferred",
    }
}

/// The weights-free conformance witness, deliberately **not** a production string: a catalog walk
/// reads no artifact, so it can never prove a tier and must never publish a measurable identity.
const WEIGHTS_FREE_CALIBRATION_FINGERPRINT: &str = "scail2-14b-candle-weights-free-conformance-v1";

/// The production calibration identity TABLE for a Candle SCAIL-2 load of `artifact_tier`.
///
/// All three shipped tiers, since sc-22736. The Candle lane RENDERS q4 and q8 — SceneWorks'
/// `crates/sceneworks-worker/src/video_jobs/candle.rs::resolve_candle_scail2_tier` accepts
/// `advanced.mlxQuantize` of 4, 8 or `<= 0`, and `pipeline::load` requires
/// `spec.quantize == config.packed_quant` — so a memory contract that stopped at dense bf16 left
/// two thirds of this lane's shipped cells with no identity for an anchor to bind. Closing it took
/// the packed layout's byte accounting (`packed_dit_bytes`), which is what the strings below now
/// stand on.
///
/// This is the TABLE, not the binding: only `production_calibration_identity`, which takes the
/// tier PROVEN from the snapshot's own `config.json` marker and canonical tier directory, may turn
/// one of these into a contract identity. `artifact_tier` is never [`LoadSpec::quantize`] read on
/// its own.
///
/// The tier is a key because three tiers are three different resident sets. The backend is a key
/// because the manifest ships ONE repository to both lanes and the two hold those bytes
/// differently — see `CALIBRATION_BACKEND`.
pub fn production_calibration_fingerprint(artifact_tier: MemoryNumericTier) -> Option<String> {
    production_calibration_fingerprint_for_shape(artifact_tier, LoadShape::EagerMaterialization)
}

fn production_calibration_fingerprint_for_shape(
    artifact_tier: MemoryNumericTier,
    load_shape: LoadShape,
) -> Option<String> {
    let tier = gen_core::Quant::affine_tier_label(artifact_tier.quant)?;
    Some(format!(
        "scail2-14b-{tier}-{CALIBRATION_BACKEND}-{}-v1",
        calibration_load_composition(load_shape)
    ))
}

const SCAIL2_DECODE_TILE_EDGES: &[u32] = &[384, 320, 256, 192];
const SCAIL2_DECODE_OVERLAPS: &[u32] = &[64];
const SCAIL2_ATTENTION_CHUNK_SIZES: &[u32] = &[67_108_864, 16_777_216];
const SCAIL2_TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8];
const SCAIL2_TRANSFORMER_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];

pub(crate) fn staged_from_memory(memory: Option<gen_core::GenerationMemory>) -> bool {
    memory.is_some_and(|m| m.stage_residency || m.chunk_attention || m.stream_transformer_blocks)
}

pub(crate) fn attention_budget_from_memory(
    memory: Option<gen_core::GenerationMemory>,
) -> candle_gen::Result<Option<usize>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(candle_gen::CandleError::Unsupported(format!(
                "{PROVIDER_ID}: attention_chunk_size requires chunk_attention"
            )));
        }
        return Ok(None);
    }
    let size = memory
        .attention_chunk_size
        .unwrap_or(SCAIL2_ATTENTION_CHUNK_SIZES[0]);
    if size == 0 {
        return Err(candle_gen::CandleError::Unsupported(format!(
            "{PROVIDER_ID}: attention_chunk_size must be > 0"
        )));
    }
    Ok(Some(size as usize))
}

pub(crate) fn transformer_window_from_memory(
    memory: Option<gen_core::GenerationMemory>,
) -> candle_gen::Result<Option<usize>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if !memory.stream_transformer_blocks {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(candle_gen::CandleError::Unsupported(format!(
                "{PROVIDER_ID}: transformer window parameters require stream_transformer_blocks"
            )));
        }
        return Ok(None);
    }
    if let Some(component) = memory.transformer_window_component {
        if !SCAIL2_TRANSFORMER_WINDOW_COMPONENTS.contains(&component) {
            return Err(candle_gen::CandleError::Unsupported(format!(
                "{PROVIDER_ID}: unsupported transformer window component {component:?}"
            )));
        }
    }
    let window = memory
        .transformer_window_size
        .unwrap_or(SCAIL2_TRANSFORMER_WINDOW_SIZES[0]);
    if window == 0 {
        return Err(candle_gen::CandleError::Unsupported(format!(
            "{PROVIDER_ID}: transformer_window_size must be > 0"
        )));
    }
    Ok(Some(window as usize))
}

pub(crate) fn selected_decode_cap(
    memory: Option<gen_core::GenerationMemory>,
) -> candle_gen::Result<Option<u32>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if !memory.tile_vae_decode {
        if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
            return Err(candle_gen::CandleError::Unsupported(format!(
                "{PROVIDER_ID}: decode parameters require tile_vae_decode"
            )));
        }
        return Ok(None);
    }
    let selected = candle_gen::request_scope::explicit_decode_tiling_with_law(
        PROVIDER_ID,
        &gen_core::WAN_VAE16_CAUSAL_TILING_LAW,
        Some(memory),
        SCAIL2_DECODE_TILE_EDGES,
        SCAIL2_DECODE_OVERLAPS,
        |_, _| Ok(()),
    )?;
    Ok(selected.and_then(|cfg| cfg.spatial.map(|sp| sp.tile_px as u32)))
}

/// Pure route-level S+D+A+T memory specification attached to `scail2_14b` (`SW-7440`).
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    const FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
        MemoryFormulaVariable::AssetBytes,
        MemoryFormulaVariable::PixelCount,
        MemoryFormulaVariable::FrameCount,
        MemoryFormulaVariable::BatchCount,
        MemoryFormulaVariable::OverlayBytes,
    ];
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardCandle,
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::WhenStreamable,
            host_to_device_block_materialization: RouteCudaCapabilityMode::WhenStreamable,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: SCAIL2_DECODE_TILE_EDGES,
            overlaps: SCAIL2_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: SCAIL2_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: SCAIL2_TRANSFORMER_WINDOW_SIZES,
            components: SCAIL2_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: gen_core::RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: gen_core::RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(WEIGHTS_FREE_CALIBRATION_FINGERPRINT),
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: true,
            allow_control: RouteControlOverlayRule::Forbidden,
            allow_extra_controls: false,
            allow_ip_adapter: RouteOverlayDirRule::Forbidden,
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

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let (artifact, adapters, tier, _source) = PreparedMemory::capture_artifacts(spec)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: artifact.facts,
        calibration_override: Some(production_calibration_identity(
            spec,
            tier,
            !adapters.is_empty(),
        )),
        architecture_facts_override: Some(architecture_facts_from_snapshot(
            PROVIDER_ID,
            &artifact.root,
            spec,
        )),
        ..Default::default()
    })
}

pub(crate) fn snapshot_architecture_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    gen_core::resolved_snapshot_root(spec)
        .map(|root| architecture_facts_from_snapshot(provider_id, root, spec))
        .unwrap_or_default()
}

pub(crate) fn architecture_facts_from_snapshot(
    _provider_id: &str,
    root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let Ok(config) = crate::config::Scail2Config::from_model_dir(root) else {
        return gen_core::MemoryArchitectureFacts::default();
    };
    let tiling = crate::VAE_TILING;
    gen_core::MemoryArchitectureFacts {
        attention_heads: af::declared(config.num_heads),
        // `head_dim()` is `dim / num_heads`; publish it only when the division is exact, so a config
        // with a non-uniform pair cannot claim a head width it does not have.
        head_dim: (config.num_heads != 0 && config.dim % config.num_heads == 0)
            .then(|| af::declared(config.head_dim()))
            .flatten(),
        transformer_blocks: af::declared(config.num_layers),
        // `patch` is `(p_t, p_h, p_w) = (1, 2, 2)` — a Rust-only field the config reader never
        // overrides; the spatial (index 1) entry is the axis this fact names.
        patch_size: af::declared(config.patch.1),
        latent_channels: af::declared(config.vae_z_dim),
        vae_spatial_scale: u32::try_from(tiling.spatial_scale)
            .ok()
            .filter(|scale| *scale != 0),
        vae_temporal_scale: u32::try_from(tiling.temporal_scale)
            .ok()
            .filter(|scale| *scale != 0),
        // The dtype the blocks compute attention and projections in on CUDA.
        activation_dtype_width: af::dtype_width(crate::model::BLOCK_DTYPE),
        attention_score_budget_elements: None,
    }
}

pub fn provider_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    PreparedMemory::prepare(spec).map(|prepared| prepared.contract)
}

/// The structural resident receipt a load of `spec` seals — the same one the loaded generator
/// carries (sc-22736).
///
/// [`request_evidence_revision`] takes that receipt, and until now only a LOADED generator held
/// one, so a caller that must PRESENT an admitted request identity — a measurement harness driving
/// this provider's own registered admission check — had no way to mint it. This exposes exactly
/// what `PreparedMemory::prepare` seals and nothing else: it opens the same artifact, proves the
/// same tier off the snapshot's own marker, and fails the same way for a non-canonical root.
pub fn structural_resident_evidence(
    spec: &LoadSpec,
) -> gen_core::Result<MemoryStructuralResidentEvidence> {
    PreparedMemory::prepare(spec).map(|prepared| prepared.structural_evidence)
}

/// The identity a **sealed** receipt publishes, or `None` when the cell cannot be proven.
///
/// An adapter overlay withholds the identity because it changes the measured tier's resident set.
fn production_calibration_identity(
    spec: &LoadSpec,
    tier: MemoryNumericTier,
    adapters_present: bool,
) -> Option<MemoryCalibrationIdentity> {
    if adapters_present {
        return None;
    }
    production_calibration_fingerprint_for_shape(tier, spec.load_shape)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AdapterRealization {
    Lora,
    Lokr,
    Loha,
    FoldedFullRank,
    Hybrid,
}

#[derive(Clone, Debug)]
struct AdapterReceipt {
    ordinal: usize,
    pin: gen_core::PinnedWeightsFile,
    canonical_path: PathBuf,
    digest: String,
    kind: AdapterKind,
    scale_bits: u32,
    pass_scales: Option<Vec<u32>>,
    expert: Option<gen_core::MoeExpert>,
    realization: AdapterRealization,
    physical_bytes: u64,
    transient_bytes: u64,
}

impl AdapterReceipt {
    fn capture(
        spec: &LoadSpec,
        ordinal: usize,
        adapter: &gen_core::AdapterSpec,
    ) -> gen_core::Result<Self> {
        if !adapter.scale.is_finite()
            || adapter
                .pass_scales
                .as_ref()
                .is_some_and(|values| values.iter().any(|value| !value.is_finite()))
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: adapter {ordinal} has a non-finite scale"
            )));
        }
        if adapter.pass_scales.is_some() || adapter.moe_expert.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: adapter {ordinal} must use its full-run scale and no expert target"
            )));
        }
        let lexical = std::path::absolute(&adapter.path)?;
        let pin = if spec.prepared_file_pins().is_prepared() {
            spec.prepared_file_pins()
                .get(&lexical)
                .cloned()
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!(
                        "{PROVIDER_ID}: sealed receipt is missing adapter {ordinal} at {}",
                        lexical.display()
                    ))
                })?
        } else {
            gen_core::PinnedWeightsFile::pin(&lexical)?
        };
        pin.ensure_unchanged()?;
        let canonical_path = pin.canonical_target_path().to_path_buf();
        let (digest, realization, physical_bytes) = pin.read_unchanged(|path| {
            let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
            if headers.is_empty() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: adapter {ordinal} contains no tensors"
                )));
            }
            let mut file = std::fs::File::open(path)?;
            let mut hasher = Sha256::new();
            let mut buffer = [0_u8; 1024 * 1024];
            loop {
                let read = file.read(&mut buffer)?;
                if read == 0 {
                    break;
                }
                hasher.update(&buffer[..read]);
            }
            let mut has_diff = false;
            let mut has_lora = false;
            let mut has_lokr = false;
            let mut has_loha = false;
            let mut physical = 0_u64;
            for tensor in headers {
                physical = physical.checked_add(tensor.data_bytes).ok_or_else(|| {
                    gen_core::Error::Msg(format!("{PROVIDER_ID}: adapter byte overflow"))
                })?;
                let name = tensor.name.to_ascii_lowercase();
                has_diff |= name.ends_with(".diff") || name.ends_with(".diff_b");
                has_lokr |= name.contains("lokr");
                has_loha |= name.contains("hada_") || name.contains("loha");
                has_lora |= name.contains("lora_") || name.ends_with(".a") || name.ends_with(".b");
            }
            if physical == 0 {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: adapter {ordinal} contains no realized tensor bytes"
                )));
            }
            let factor_kinds = u8::from(has_lora) + u8::from(has_lokr) + u8::from(has_loha);
            let realization = if has_diff && factor_kinds > 0 {
                AdapterRealization::Hybrid
            } else if has_diff {
                AdapterRealization::FoldedFullRank
            } else if has_lokr {
                AdapterRealization::Lokr
            } else if has_loha {
                AdapterRealization::Loha
            } else {
                AdapterRealization::Lora
            };
            Ok::<_, gen_core::Error>((format!("{:x}", hasher.finalize()), realization, physical))
        })?;
        Ok(Self {
            ordinal,
            pin,
            canonical_path,
            digest,
            kind: adapter.kind,
            scale_bits: adapter.scale.to_bits(),
            pass_scales: adapter
                .pass_scales
                .as_ref()
                .map(|values| values.iter().map(|value| value.to_bits()).collect()),
            expert: adapter.moe_expert,
            realization,
            physical_bytes,
            // Every Candle adapter is folded into the dense CPU map and released after build.
            transient_bytes: physical_bytes,
        })
    }

    fn ensure_unchanged(
        &self,
        ordinal: usize,
        adapter: &gen_core::AdapterSpec,
    ) -> gen_core::Result<()> {
        let path = std::fs::canonicalize(&adapter.path)?;
        let pass_scales = adapter.pass_scales.as_ref().map(|values| {
            values
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        });
        if self.ordinal != ordinal
            || path != self.canonical_path
            || self.kind != adapter.kind
            || self.scale_bits != adapter.scale.to_bits()
            || self.pass_scales != pass_scales
            || self.expert != adapter.moe_expert
            || self.digest.len() != 64
            || self.physical_bytes == 0
            || self.transient_bytes != self.physical_bytes
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: adapter {ordinal} crossed its immutable loader receipt"
            )));
        }
        let _ = self.realization;
        self.pin.ensure_unchanged()
    }
}

#[derive(Clone, Debug)]
struct ArtifactReceipt {
    root: PathBuf,
    pins: Vec<gen_core::PinnedWeightsFile>,
    /// The exact identity in [`CANONICAL_SOURCES`] the root is bound to, when it is one and the
    /// route is the public one; `None` for every other snapshot.
    source: Option<SceneWorksSnapshot>,
    /// The tier PROVEN from the snapshot's own `config.json` marker, never `LoadSpec::quantize`
    /// read on its own (sc-22736).
    packed: Option<Quant>,
    facts: MemoryAssetFacts,
}

impl ArtifactReceipt {
    fn capture(spec: &LoadSpec) -> gen_core::Result<Self> {
        let WeightsSource::Dir(root) = &spec.weights else {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: requires directory weights"
            )));
        };
        let lexical_root = std::path::absolute(root)?;
        let root = std::fs::canonicalize(root)?;
        let config = crate::config::Scail2Config::from_model_dir(&root)
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        // sc-22736: the tier is the ARTIFACT's — the `quantization.bits` marker the converter wrote
        // into the snapshot's own `config.json`, which is the very value `pipeline::load` compares
        // `spec.quantize` against. A request that disagrees with the artifact is refused here for
        // the same reason the loader refuses it: the two would then describe different resident
        // sets under one receipt.
        let packed = config.packed_quant;
        if spec.quantize != packed {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: requested tier {:?} does not match the snapshot's {packed:?} DiT layout",
                spec.quantize
            )));
        }
        if !matches!(packed, None | Some(Quant::Q4) | Some(Quant::Q8)) {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: unsupported on-disk quantization {packed:?}"
            )));
        }
        let files = crate::pipeline::SHARED_TIER_FILES
            .iter()
            .map(|name| root.join(name))
            .collect::<Vec<_>>();
        for file in &files {
            if !file.is_file() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: canonical tier is missing {}",
                    file.display()
                )));
            }
        }
        let pins = files
            .iter()
            .map(|file| {
                let lexical = lexical_root.join(file.file_name().expect("direct file"));
                if spec.prepared_file_pins().is_prepared() {
                    spec.prepared_file_pins()
                        .get(&lexical)
                        .cloned()
                        .ok_or_else(|| {
                            gen_core::Error::Unsupported(format!(
                                "{PROVIDER_ID}: sealed receipt is missing {}",
                                lexical.display()
                            ))
                        })
                } else {
                    gen_core::PinnedWeightsFile::pin(file)
                }
            })
            .collect::<gen_core::Result<Vec<_>>>()?;
        let component_bytes = |name: &str| -> gen_core::Result<u64> {
            let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(root.join(name))?;
            if headers.is_empty() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: {name} contains no tensors"
                )));
            }
            headers.into_iter().try_fold(0_u64, |total, tensor| {
                total
                    .checked_add(tensor.materialized_bytes(4)?)
                    .ok_or_else(|| {
                        gen_core::Error::Msg(format!("{PROVIDER_ID}: component byte overflow"))
                    })
            })
        };
        let conditioning_bytes = component_bytes("t5_encoder.safetensors")?
            .checked_add(component_bytes("clip.safetensors")?)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{PROVIDER_ID}: conditioning byte overflow"))
            })?;
        // The DiT is the ONE component whose realization moves with the tier: a packed snapshot's
        // projections stay packed in memory (`QLinear::Quantized`), while every dense leaf — and
        // the whole of the TE, CLIP and VAE, which the packer never touches — is a float tensor. The
        // block leaves are held at the block dtype and all the others at F32 (`dit_leaf_bytes`).
        let transformer_bytes = match packed {
            None => dense_dit_bytes(&root.join("dit.safetensors"))?,
            Some(quant) => packed_dit_bytes(
                &root.join("dit.safetensors"),
                quant,
                &crate::pipeline::stored_dit_widths(&config, quant)
                    .map_err(|error| gen_core::Error::Unsupported(error.to_string()))?,
            )?,
        };
        let decoder_bytes = component_bytes("vae.safetensors")?;
        let base_bytes = conditioning_bytes
            .checked_add(transformer_bytes)
            .and_then(|value| value.checked_add(decoder_bytes))
            .ok_or_else(|| gen_core::Error::Msg(format!("{PROVIDER_ID}: base byte overflow")))?;
        let receipt = Self {
            root: root.clone(),
            pins,
            source: canonical_artifact_path(&root, packed)
                .filter(|_| spec.resolved_route.as_deref() == Some(PROVIDER_ID)),
            packed,
            facts: MemoryAssetFacts {
                base_bytes,
                conditioning_bytes,
                transformer_bytes,
                decoder_bytes,
                // Dense-folded Candle adapters have zero steady overlay residency.
                overlay_bytes: 0,
            },
        };
        receipt.ensure_unchanged()?;
        Ok(receipt)
    }

    fn ensure_unchanged(&self) -> gen_core::Result<()> {
        for pin in &self.pins {
            pin.ensure_unchanged()?;
        }
        for name in crate::pipeline::SHARED_TIER_FILES {
            if !self.root.join(name).is_file() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: direct artifact inventory changed after admission"
                )));
            }
        }
        Ok(())
    }
}

/// The snapshot subdirectory the manifest ships each tier of `SceneWorks/scail2-mlx` under.
const fn tier_directory(packed: Option<Quant>) -> &'static str {
    // `None` is unreachable: `ArtifactReceipt::capture` refuses every other marker before this is
    // asked.
    match Quant::affine_tier_label(packed) {
        Some(directory) => directory,
        None => "unsupported",
    }
}

/// Bytes one float DiT leaf is held at: the block projections at the dtype they compute in, every
/// other leaf at F32.
fn dit_leaf_bytes(
    header: &gen_core::weightsmeta::SafetensorsTensorHeader,
) -> gen_core::Result<u64> {
    let dtype = if crate::model::is_block_compute_tensor(&header.name) {
        crate::model::BLOCK_DTYPE
    } else {
        candle_gen::candle_core::DType::F32
    };
    header.materialized_bytes(dtype.size_in_bytes() as u64)
}

/// Bytes the Candle loader materializes for the dense bf16 SCAIL-2 DiT.
fn dense_dit_bytes(path: &Path) -> gen_core::Result<u64> {
    let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
    if headers.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: {} contains no tensors",
            path.display()
        )));
    }
    headers.iter().try_fold(0_u64, |total, header| {
        total
            .checked_add(dit_leaf_bytes(header)?)
            .ok_or_else(|| gen_core::Error::Msg(format!("{PROVIDER_ID}: DiT byte overflow")))
    })
}

/// Bytes the Candle loader materializes for a PACKED SCAIL-2 DiT (sc-22736).
///
/// The two realizations in one file are priced separately, because that is what the loader builds:
///
/// * an MLX-affine packed projection (`<base>.weight` as `U32` plus `<base>.scales` /
///   `<base>.biases`) is re-packed into a GGUF `QLinear::Quantized` weight — `Q4_1` at 20 bytes per
///   32 elements, `Q8_0` at 34 — and the affine scales/biases are CONSUMED by that repack, so they
///   carry no residency of their own;
/// * every remaining leaf is a dense tensor, charged at the dtype it is held in ([`dit_leaf_bytes`]).
///
/// The typed geometry is cross-checked rather than trusted: a packed base must carry both affine
/// leaves, the group-64 width must come out to exactly the selected bit width, and an orphan
/// `.scales` / `.biases` or an unaccounted non-float leaf is a refusal. That is the same shape
/// `gen_core_memory_wan`'s `packed_transformer_bytes` enforces for the Wan tiers, which is the
/// other consumer of these same MLX-affine rehosts.
///
/// A stored GGML block is admitted against `widths` — the marker's `bits` plus any declared
/// `overrides` (SW-7285) — and charged its own stored bytes, so a declared Q8_0 override under a
/// Q4 marker is priced at its 34-byte blocks.
fn packed_dit_bytes(
    path: &Path,
    quant: Quant,
    widths: &candle_gen::quant::stored_ggml::StoredGgmlWidths,
) -> gen_core::Result<u64> {
    use std::collections::{BTreeMap, BTreeSet};

    const GROUP: usize = 64;
    /// GGUF `Q4_1` / `Q8_0` block bytes for one 32-element block.
    const BLOCK_ELEMENTS: u64 = 32;
    let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
    let tensors = headers
        .into_iter()
        .map(|header| (header.name.clone(), header))
        .collect::<BTreeMap<_, _>>();
    let mut packed_bases = BTreeSet::new();
    let mut packed = 0_u64;
    // A Candle-native GGML tier (SW-7285): the stored blocks ARE the resident GGUF weight, so they
    // are charged their own stored bytes — never a float width — and their widths must be the
    // declared ones (every override's count included).
    widths
        .admit_headers(tensors.values())
        .map_err(|error| gen_core::Error::Unsupported(format!("{PROVIDER_ID}: {error}")))?;
    for weight in tensors
        .values()
        .filter(|header| header.name.ends_with(".weight"))
    {
        let Some((dtype, ..)) = candle_gen::quant::stored_ggml::stored_header_geometry(weight)
        else {
            continue;
        };
        let base = weight.name.strip_suffix(".weight").expect("suffix checked");
        if tensors.contains_key(&format!("{base}.scales"))
            || tensors.contains_key(&format!("{base}.biases"))
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: stored {dtype:?} projection {base} is not a GGML block weight \
                 stored one way"
            )));
        }
        packed = packed.checked_add(weight.data_bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!("{PROVIDER_ID}: packed resident total overflow"))
        })?;
        packed_bases.insert(base.to_owned());
    }
    for weight in tensors
        .values()
        .filter(|header| header.name.ends_with(".weight") && header.shape.len() == 2)
    {
        let base = weight.name.strip_suffix(".weight").expect("suffix checked");
        let (Some(scales), Some(biases)) = (
            tensors.get(&format!("{base}.scales")),
            tensors.get(&format!("{base}.biases")),
        ) else {
            // A dense 2-D leaf beside packed ones is legitimate (the packer skips norms and
            // embeddings); the dense fold below charges it.
            continue;
        };
        if weight.dtype != gen_core::weightsmeta::Dtype::U32
            || !scales.is_float()
            || !biases.is_float()
            || scales.shape != biases.shape
            || scales.shape.len() != 2
            || scales.shape.first() != weight.shape.first()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: packed {base} has invalid typed geometry"
            )));
        }
        let input = scales.shape[1]
            .checked_mul(GROUP)
            .ok_or_else(|| gen_core::Error::Msg(format!("{PROVIDER_ID}: packed input overflow")))?;
        let packed_bits = weight.shape[1]
            .checked_mul(32)
            .and_then(|bits| bits.checked_div(input))
            .ok_or_else(|| {
                gen_core::Error::Unsupported(format!("{PROVIDER_ID}: packed width is inconsistent"))
            })?;
        if input == 0 || packed_bits != quant.bits() as usize {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: packed {base} does not encode Q{} group-{GROUP}",
                quant.bits()
            )));
        }
        let elements = u64::try_from(weight.shape[0])
            .ok()
            .and_then(|rows| {
                u64::try_from(input)
                    .ok()
                    .and_then(|cols| rows.checked_mul(cols))
            })
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{PROVIDER_ID}: packed element count overflow"))
            })?;
        if !elements.is_multiple_of(BLOCK_ELEMENTS) {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: packed {base} element count is not block aligned"
            )));
        }
        let bytes = elements
            .checked_div(BLOCK_ELEMENTS)
            .and_then(|blocks| blocks.checked_mul(if quant == Quant::Q4 { 20 } else { 34 }))
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{PROVIDER_ID}: packed resident bytes overflow"))
            })?;
        packed = packed.checked_add(bytes).ok_or_else(|| {
            gen_core::Error::Msg(format!("{PROVIDER_ID}: packed resident total overflow"))
        })?;
        packed_bases.insert(base.to_owned());
    }
    if packed_bases.is_empty() {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: {} has no packed transformer weights",
            path.display()
        )));
    }
    let dense = tensors.values().try_fold(0_u64, |total, header| {
        if let Some(base) = header
            .name
            .strip_suffix(".scales")
            .or_else(|| header.name.strip_suffix(".biases"))
        {
            if !packed_bases.contains(base) {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: orphan packed leaf {}",
                    header.name
                )));
            }
            // Consumed by the GGUF repack; charged inside the packed weight above.
            return Ok(total);
        }
        if header
            .name
            .strip_suffix(".weight")
            .is_some_and(|base| packed_bases.contains(base))
        {
            return Ok(total);
        }
        if !header.is_float() {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: unaccounted non-float tensor {}",
                header.name
            )));
        }
        total
            .checked_add(dit_leaf_bytes(header)?)
            .ok_or_else(|| gen_core::Error::Msg(format!("{PROVIDER_ID}: dense residual overflow")))
    })?;
    packed.checked_add(dense).ok_or_else(|| {
        gen_core::Error::Msg(format!(
            "{PROVIDER_ID}: transformer resident bytes overflow"
        ))
    })
}

/// The identity in [`CANONICAL_SOURCES`] whose repository directory AND revision `root` both carry,
/// under the tier directory `packed` names. Repository and revision are matched as a pair, so the
/// MLX repository never borrows the twin's revision or the reverse.
fn canonical_artifact_path(root: &Path, packed: Option<Quant>) -> Option<SceneWorksSnapshot> {
    let tier = tier_directory(packed);
    if root.file_name().and_then(|name| name.to_str()) != Some(tier) {
        return None;
    }
    let has = |wanted: &str| {
        root.components()
            .any(|part| part.as_os_str().to_str() == Some(wanted))
    };
    CANONICAL_SOURCES.admitted(tier).find(|source| {
        (has(&source.hf_cache_dir()) || has(&source.app_cache_dir())) && has(source.revision)
    })
}

#[derive(Clone, Debug)]
pub(crate) struct PreparedMemory {
    pub(crate) contract: MemoryProviderContract,
    pub(crate) structural_evidence: MemoryStructuralResidentEvidence,
    tier: MemoryNumericTier,
    artifact: ArtifactReceipt,
    adapters: Vec<AdapterReceipt>,
    active_context: Arc<Mutex<Option<MemoryRunContext>>>,
}

impl PreparedMemory {
    fn capture_artifacts(
        spec: &LoadSpec,
    ) -> gen_core::Result<(
        ArtifactReceipt,
        Vec<AdapterReceipt>,
        MemoryNumericTier,
        SceneWorksSnapshot,
    )> {
        validate_load_spec(spec)?;
        spec.validate_prepared_file_pins()?;
        let adapters = spec
            .adapters
            .iter()
            .enumerate()
            .map(|(ordinal, adapter)| AdapterReceipt::capture(spec, ordinal, adapter))
            .collect::<gen_core::Result<Vec<_>>>()?;
        let artifact = ArtifactReceipt::capture(spec)?;
        // The numeric tier is the ARTIFACT's proven one (sc-22736): the DiT's packed marker decides
        // it, and `Precision::Bf16` stays the source precision every tier was packed from.
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: artifact.packed,
            component_precision_floors: &[],
        };
        let Some(source) = artifact.source else {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: weights must be the canonical {}/{} artifact",
                CANONICAL_SOURCES.describe(tier_directory(artifact.packed)),
                tier_directory(artifact.packed)
            )));
        };
        Ok((artifact, adapters, tier, source))
    }

    pub(crate) fn prepare(spec: &LoadSpec) -> gen_core::Result<Self> {
        let (artifact, adapters, tier, source) = Self::capture_artifacts(spec)?;
        let runtime = RouteMemoryRuntimeFacts {
            asset_facts: artifact.facts,
            calibration_override: Some(production_calibration_identity(
                spec,
                tier,
                !adapters.is_empty(),
            )),
            architecture_facts_override: Some(architecture_facts_from_snapshot(
                PROVIDER_ID,
                &artifact.root,
                spec,
            )),
            ..Default::default()
        };
        let contract = crate::pipeline::route().derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime,
        )?;
        let structural_evidence =
            build_structural_evidence(&artifact, source, &adapters, tier, spec.load_shape);
        structural_evidence.validate()?;
        Ok(Self {
            contract,
            structural_evidence,
            tier,
            artifact,
            adapters,
            active_context: Arc::new(Mutex::new(None)),
        })
    }

    pub(crate) fn ensure_unchanged(
        &self,
        adapters: &[gen_core::AdapterSpec],
    ) -> gen_core::Result<()> {
        self.artifact.ensure_unchanged()?;
        if adapters.len() != self.adapters.len() {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: adapter stack changed after admission"
            )));
        }
        for (ordinal, (receipt, adapter)) in self.adapters.iter().zip(adapters).enumerate() {
            receipt.ensure_unchanged(ordinal, adapter)?;
        }
        Ok(())
    }
}

/// Shape-only check of an admitted `evidence_revision`. Admission sees no [`GenerationRequest`], so
/// this is all that can be verified there — it deliberately does **not** return the embedded source
/// digest for reuse, because feeding that digest back into [`request_evidence_revision`] validated
/// the engine's own claim against itself and bound no carrier bytes at all.
fn validate_context_revision_shape(
    evidence: &MemoryStructuralResidentEvidence,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    let parts = context.evidence_revision.split(':').collect::<Vec<_>>();
    if parts.len() != 4
        || parts[0] != "scail2-resident-v1"
        || parts[1] != evidence.receipt_sha256
        || parts[2].len() != 64
        || !parts[2].bytes().all(|byte| byte.is_ascii_hexdigit())
        || parts[3].len() != 64
        || !parts[3].bytes().all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: request evidence identity does not match the sealed artifact"
        )));
    }
    Ok(())
}

/// Provider-owned digest of the *actual* animation carrier bytes: the character image, its paired
/// color mask, and every driving frame/mask pair, each bound by geometry **and** pixel content. Wan
/// hashes every clip frame (as the since-retired SVD hashed `reference.pixels`); SCAIL-2 previously
/// bound only the caller-declared `WxH`, so two requests that differed only in pixel content shared
/// one identity.
pub fn carrier_source_digest(request: &GenerationRequest) -> gen_core::Result<String> {
    let carrier = request.scail2_animation_conditioning()?;
    let mut hasher = Sha256::new();
    hasher.update(CARRIER_DIGEST_DOMAIN.as_bytes());
    hasher.update(request.video_mode.as_deref().unwrap_or_default().as_bytes());
    for (role, image) in [
        ("character", carrier.character),
        ("character-mask", carrier.character_mask),
    ] {
        hasher.update(role.as_bytes());
        hasher.update(image.width.to_le_bytes());
        hasher.update(image.height.to_le_bytes());
        hasher.update(Sha256::digest(&image.pixels));
    }
    if carrier.driving_frames.len() != carrier.driving_masks.len() {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: driving frames and masks are not a one-to-one sequence"
        )));
    }
    hasher.update((carrier.driving_frames.len() as u64).to_le_bytes());
    for (index, (frame, mask)) in carrier
        .driving_frames
        .iter()
        .zip(carrier.driving_masks)
        .enumerate()
    {
        hasher.update((index as u64).to_le_bytes());
        hasher.update(frame.width.to_le_bytes());
        hasher.update(frame.height.to_le_bytes());
        hasher.update(Sha256::digest(&frame.pixels));
        hasher.update(mask.width.to_le_bytes());
        hasher.update(mask.height.to_le_bytes());
        hasher.update(Sha256::digest(&mask.pixels));
    }
    Ok(format!("{:x}", hasher.finalize()))
}

/// The one place the executing identity is derived, for both this provider and any admitting
/// caller (the Wan `request_evidence_revision` shape). The carrier digest comes from the
/// request's own bytes, never from the revision being checked.
pub fn request_evidence_revision(
    evidence: &MemoryStructuralResidentEvidence,
    request: &GenerationRequest,
    selection: gen_core::MemorySelection,
) -> gen_core::Result<String> {
    validate_generation_request(request)?;
    let mode = request.video_mode.as_deref().unwrap_or_default();
    let carrier = request.scail2_animation_conditioning()?;
    let identity = gen_core::MemoryStructuralResidentRequestIdentity {
        source_digest: carrier_source_digest(request)?,
        mode: mode.to_owned(),
        carrier_shape: carrier.identity_shape(mode)?,
        width: request.width,
        height: request.height,
        frames: request.frames.unwrap_or_default(),
        fps: request.fps.unwrap_or_default(),
        reference_count: request.memory_reference_count(),
        seed: request.seed,
        sampler: request.sampler.as_deref().map(str::to_owned),
        scheduler: request.scheduler.as_deref().map(str::to_owned),
        steps: request.steps,
        guidance: request.guidance,
        scheduler_shift: request.scheduler_shift,
        selection,
    };
    evidence.evidence_revision(&identity)
}

fn validate_context_identity(
    memory: &PreparedMemory,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    memory.structural_evidence.validate()?;
    validate_context_revision_shape(&memory.structural_evidence, context)
}

fn validate_request_identity(
    memory: &PreparedMemory,
    context: &MemoryRunContext,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    validate_context_revision_shape(&memory.structural_evidence, context)?;
    let actual =
        request_evidence_revision(&memory.structural_evidence, request, context.selection)?;
    if actual != context.evidence_revision {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: actual generation request crossed its admitted identity"
        )));
    }
    Ok(())
}

/// Refuse a memory-managed generate whose request is not the one the admitted scope opened.
/// `active_context` was armed and cleared but never read, so a crossed request could execute under
/// another request's admission (Wan's `ActiveEvidenceGuard` enforces this, as the since-retired
/// SVD's `ACTIVE_EVIDENCE` did).
pub(crate) fn validate_active_request(
    memory: &PreparedMemory,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    if request.memory.is_none() {
        return Ok(());
    }
    let active = candle_gen::lock_recover(&memory.active_context);
    let Some(context) = active.as_ref() else {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: memory-managed generation requires an admitted memory scope"
        )));
    };
    validate_request_identity(memory, context, request)
}

struct ActiveScail2ContextGuard {
    active_context: Arc<Mutex<Option<MemoryRunContext>>>,
    armed: bool,
}

impl ActiveScail2ContextGuard {
    fn install(memory: &PreparedMemory, context: &MemoryRunContext) -> Self {
        *candle_gen::lock_recover(&memory.active_context) = Some(context.clone());
        Self {
            active_context: Arc::clone(&memory.active_context),
            armed: true,
        }
    }

    fn clear(&mut self) {
        if self.armed {
            *candle_gen::lock_recover(&self.active_context) = None;
            self.armed = false;
        }
    }
}

impl Drop for ActiveScail2ContextGuard {
    fn drop(&mut self) {
        self.clear();
    }
}

fn build_structural_evidence(
    artifact: &ArtifactReceipt,
    source: SceneWorksSnapshot,
    adapters: &[AdapterReceipt],
    tier: MemoryNumericTier,
    load_shape: LoadShape,
) -> MemoryStructuralResidentEvidence {
    let variant = tier_directory(artifact.packed);
    // The bound identity, spelled owner-qualified like `CANONICAL_REPOSITORY`, so the MLX re-host's
    // receipt bytes are unchanged and a Candle-twin receipt names the twin.
    let repository = format!("SceneWorks/{}", source.repository);
    let mut hasher = Sha256::new();
    hasher.update(&repository);
    hasher.update(source.revision);
    // sc-22736: both lanes seal the same `SceneWorks/scail2-mlx` bf16 root, so without a backend
    // token the two receipts are the same 64 hex characters.
    hasher.update(CALIBRATION_BACKEND);
    hasher.update(variant);
    // Preserve the eager BF16 receipt while binding deferred materialization distinctly.
    if load_shape == LoadShape::DeferredMaterialization {
        hasher.update(b"\0deferred-materialization");
    }
    for pin in &artifact.pins {
        hasher.update(format!("{pin:?}"));
    }
    for adapter in adapters {
        hasher.update(adapter.ordinal.to_le_bytes());
        hasher.update(adapter.canonical_path.to_string_lossy().as_bytes());
        hasher.update(adapter.digest.as_bytes());
        hasher.update(format!("{:?}", adapter.kind));
        hasher.update(adapter.scale_bits.to_le_bytes());
        hasher.update(adapter.physical_bytes.to_le_bytes());
        hasher.update(adapter.transient_bytes.to_le_bytes());
    }
    MemoryStructuralResidentEvidence {
        abi: MEMORY_STRUCTURAL_RESIDENT_EVIDENCE_ABI,
        provider_id: PROVIDER_ID.to_owned(),
        repository,
        revision: source.revision.to_owned(),
        variant: variant.to_owned(),
        receipt_sha256: format!("{:x}", hasher.finalize()),
        tier,
        load_shape,
        asset_facts: artifact.facts,
        request_transient_bytes: adapters.iter().fold(0_u64, |sum, adapter| {
            sum.saturating_add(adapter.transient_bytes)
        }),
        direct_file_count: artifact.pins.len() as u32,
        adapter_count: adapters.len() as u32,
    }
}

fn validate_load_spec(spec: &LoadSpec) -> gen_core::Result<()> {
    // sc-22736: `quantize` names which SHIPPED tier of the canonical rehost is being opened — the
    // loader compares it to the snapshot's own `quantization.bits` marker and refuses a
    // disagreement — so Q4 and Q8 are inside the public surface. It is never a request to pack a
    // dense checkpoint at load: `ArtifactReceipt::capture` requires the artifact to already carry
    // the tier being named.
    if spec.precision != Precision::Bf16
        || !matches!(spec.quantize, None | Some(Quant::Q4) | Some(Quant::Q8))
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: load is outside the shipped public animation surface"
        )));
    }
    gen_core::reject_unknown_components(spec, &[], PROVIDER_ID)
}

fn validate_route(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    let geometry = context.geometry;
    if !matches!(context.mode.as_key(), "animation" | "replacement")
        || geometry.batch != 1
        || geometry.reference_count != 1
        || !context.has_reference
        || !PUBLIC_BUCKETS.contains(&(geometry.width, geometry.height))
        || !PUBLIC_FRAMES.contains(&geometry.frames)
        || context.use_pid
        || context.has_phases
        || context
            .overlay
            .as_deref()
            .is_some_and(|overlay| overlay != "adapter")
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: requires the exact one-character animation/replacement route"
        )));
    }
    candle_gen::request_scope::admit(gen_core::standard_memory_strategy_safety_check(
        contract,
        context,
        Some(tier),
        None,
    ))
}

pub(crate) fn safety_check(
    memory: &PreparedMemory,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::from_validation(
        memory
            .artifact
            .ensure_unchanged()
            .and_then(|_| validate_context_identity(memory, context))
            .and_then(|_| validate_route(&memory.contract, memory.tier, context)),
    )
}

/// A declared geometry backed by exactly `width * height * 3` RGB8 bytes.
fn is_exact_rgb8(image: &gen_core::Image) -> bool {
    u64::from(image.width)
        .checked_mul(u64::from(image.height))
        .and_then(|pixels| pixels.checked_mul(3))
        .and_then(|bytes| usize::try_from(bytes).ok())
        .is_some_and(|bytes| bytes != 0 && bytes == image.pixels.len())
}

pub(crate) fn validate_generation_request(request: &GenerationRequest) -> gen_core::Result<()> {
    let carrier = request.scail2_animation_conditioning()?;
    let frames = request.frames.unwrap_or_default();
    if !matches!(
        request.video_mode.as_deref(),
        Some("animation" | "replacement")
    ) || !PUBLIC_BUCKETS.contains(&(request.width, request.height))
        || !PUBLIC_FRAMES.contains(&frames)
        || request.fps != Some(16)
        || u32::try_from(carrier.driving_frames.len()).unwrap_or(u32::MAX) != frames
        || carrier.driving_masks.len() != carrier.driving_frames.len()
        || carrier
            .driving_frames
            .iter()
            .chain(carrier.driving_masks)
            .any(|frame| (frame.width, frame.height) != (request.width, request.height))
        // A declared `WxH` with an empty or short buffer is not a carrier. Wan (and formerly SVD)
        // verify `w*h*3 == pixels.len()`; without it a carrier of empty buffers validated.
        || [carrier.character, carrier.character_mask]
            .into_iter()
            .chain(carrier.driving_frames)
            .chain(carrier.driving_masks)
            .any(|image| !is_exact_rgb8(image))
        || request.count != 1
        || request.use_pid()
        || request.features.phases.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: request left the admitted animation/replacement envelope"
        )));
    }
    let _ = selected_decode_cap(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    let _ = attention_budget_from_memory(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    let _ = transformer_window_from_memory(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    Ok(())
}

pub(crate) fn prepare_execution(
    memory: &PreparedMemory,
    device: Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    memory.artifact.ensure_unchanged()?;
    validate_context_identity(memory, context)?;
    validate_route(&memory.contract, memory.tier, context)?;
    let memory_for_validate = memory.clone();
    let context_for_validate = context.clone();
    let sync_device = device.clone();
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        PROVIDER_ID,
        device,
        &memory.contract,
        context,
    )?
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(40)?
    .with_request_validator(move |request| {
        validate_request_identity(&memory_for_validate, &context_for_validate, request)
    });
    let mut active_guard = Some(ActiveScail2ContextGuard::install(memory, context));
    Ok(Some(plan.into_handle_with_action(move |_| {
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(candle_gen::gen_core::Error::from);
        if let Some(mut guard) = active_guard.take() {
            guard.clear();
        }
        sync
    })))
}

fn is_weights_free_contract(contract: &MemoryProviderContract) -> bool {
    contract
        .calibration
        .as_ref()
        .is_some_and(|id| id.fingerprint == WEIGHTS_FREE_CALIBRATION_FINGERPRINT)
}

fn weights_free_tier(spec: &LoadSpec) -> gen_core::Result<MemoryNumericTier> {
    validate_load_spec(spec)?;
    Ok(MemoryNumericTier {
        precision: Precision::Bf16,
        quant: spec.quantize,
        component_precision_floors: &[],
    })
}

fn scail2_registered_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if is_weights_free_contract(contract) {
        let decision =
            weights_free_tier(spec).and_then(|tier| validate_route(contract, tier, context));
        return MemorySafetyDecision::from_validation(decision);
    }
    match PreparedMemory::prepare(spec) {
        Ok(prepared) if contract != &prepared.contract => MemorySafetyDecision::Reject {
            reason: format!(
                "{PROVIDER_ID}: caller contract does not match the sealed load receipt"
            ),
        },
        Ok(prepared) => MemorySafetyDecision::from_validation(
            validate_context_identity(&prepared, context)
                .and_then(|_| validate_route(&prepared.contract, prepared.tier, context)),
        ),
        Err(error) => MemorySafetyDecision::rejected(error),
    }
}

fn scail2_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> gen_core::Result<Vec<gen_core::MemoryBehaviorFixture>> {
    if !matches!(
        contract
            .capability(strategy)
            .map(|capability| &capability.support),
        Some(MemoryStrategySupport::Implemented)
    ) {
        return Ok(Vec::new());
    }
    let tier = if is_weights_free_contract(contract) {
        weights_free_tier(spec)?
    } else {
        PreparedMemory::prepare(spec)?.tier
    };
    let mut context = gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        tier,
        gen_core::MemoryBehaviorRoute {
            mode: gen_core::MemoryMode::Other("animation".to_owned()),
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.geometry.width = PUBLIC_BUCKETS[0].0;
    context.geometry.height = PUBLIC_BUCKETS[0].1;
    context.geometry.frames = PUBLIC_FRAMES[0];
    if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
        context.selection.parameters.decode_tile_edge = SCAIL2_DECODE_TILE_EDGES.first().copied();
        context.selection.parameters.decode_overlap = SCAIL2_DECODE_OVERLAPS.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedAttention) {
        context.selection.parameters.attention_chunk_size =
            SCAIL2_ATTENTION_CHUNK_SIZES.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedTransformerResidency) {
        context.selection.parameters.transformer_window_size =
            SCAIL2_TRANSFORMER_WINDOW_SIZES.first().copied();
        context.selection.parameters.transformer_window_component =
            SCAIL2_TRANSFORMER_WINDOW_COMPONENTS.first().copied();
    }
    contract.validate_selection(&context.selection)?;
    let mut fixture = gen_core::MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free SCAIL-2 Candle memory behavior".to_owned();
    Ok(vec![fixture])
}

fn scail2_prepare_registered_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if !is_weights_free_contract(contract) {
        let prepared = PreparedMemory::prepare(spec)?;
        return prepare_execution(&prepared, Device::Cpu, context);
    }
    let tier = weights_free_tier(spec)?;
    validate_route(contract, tier, context)?;
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        PROVIDER_ID,
        Device::Cpu,
        contract,
        context,
    )?
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(40)?;
    Ok(Some(plan.into_handle_with_action(|_| {
        candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(Device::Cpu),
        )
        .map_err(candle_gen::gen_core::Error::from)
    })))
}

pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: PROVIDER_ID,
    contract: provider_contract,
    safety_check: scail2_registered_safety,
};

pub const MEMORY_EXECUTION: gen_core::MemoryExecutionRegistration =
    gen_core::MemoryExecutionRegistration {
        provider_id: PROVIDER_ID,
        valid_fixtures: scail2_valid_fixtures,
        prepare_execution: scail2_prepare_registered_execution,
    };

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use candle_gen::gen_core::{Conditioning, GenerationRequest, Image, ReplacementMode};

    fn image(width: u32, height: u32) -> Image {
        tinted_image(width, height, 7)
    }

    fn tinted_image(width: u32, height: u32, tint: u8) -> Image {
        Image {
            width,
            height,
            pixels: vec![tint; width as usize * height as usize * 3],
        }
    }

    pub(crate) fn request(mode: &str, width: u32, height: u32, frames: u32) -> GenerationRequest {
        GenerationRequest {
            prompt: "dance".to_owned(),
            width,
            height,
            count: 1,
            frames: Some(frames),
            fps: Some(16),
            video_mode: Some(mode.into()),
            conditioning: vec![
                Conditioning::Reference {
                    image: image(2, 2),
                    strength: None,
                },
                Conditioning::Mask { image: image(2, 2) },
                Conditioning::ControlClip {
                    frames: (0..frames).map(|_| image(width, height)).collect(),
                    mask: (0..frames).map(|_| image(width, height)).collect(),
                    masking_strength: 1.0,
                    start_frame: 0,
                    mode: ReplacementMode::default(),
                },
            ],
            ..Default::default()
        }
    }

    #[test]
    fn public_cells_and_sdat_contract_are_exact() {
        for &(width, height) in PUBLIC_BUCKETS {
            for &frames in PUBLIC_FRAMES {
                for mode in ["animation", "replacement"] {
                    validate_generation_request(&request(mode, width, height, frames)).unwrap();
                }
            }
        }
        let eager_spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/unread")));
        let eager = crate::pipeline::route()
            .weights_free_memory_contract(&eager_spec)
            .unwrap();
        gen_core_testkit::check_memory_strategy_contract(&eager).unwrap();
        for strategy in MemoryStrategy::ALL {
            let expected = if strategy == MemoryStrategy::BoundedTransformerResidency {
                MemoryStrategySupport::Missing
            } else {
                MemoryStrategySupport::Implemented
            };
            assert_eq!(eager.capability(strategy).unwrap().support, expected);
        }

        let deferred_spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("/unread")))
            .with_load_shape(LoadShape::DeferredMaterialization);
        let deferred = crate::pipeline::route()
            .weights_free_memory_contract(&deferred_spec)
            .unwrap();
        gen_core_testkit::check_memory_strategy_contract(&deferred).unwrap();
        for strategy in MemoryStrategy::ALL {
            assert_eq!(
                deferred.capability(strategy).unwrap().support,
                MemoryStrategySupport::Implemented
            );
        }

        let registry = crate::register_providers(gen_core::ProviderRegistryBuilder::new());
        // CUDA's route already owns the memory bindings. Only the CPU witness
        // needs the explicit surface registration.
        #[cfg(not(feature = "cuda"))]
        let registry = crate::register_memory_contract_surfaces(registry);
        let registry = registry.build().unwrap();
        gen_core_testkit::memory_strategy_registry_conformance(&registry, &eager_spec);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &eager_spec);
    }

    /// AC (epic SC-22657, E2): the contract publishes the architecture axes read from the snapshot's
    /// own `config.json` — the very call `pipeline::load` makes — and the weights-free surface
    /// publishes none of them.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        // The upstream `configs/config-14b.json` layout, cut down to the keys
        // `Scail2Config::from_model_dir` reads.
        std::fs::write(
            root.join("config.json"),
            br#"{
                "dim": 5120,
                "ffn_dim": 13824,
                "num_heads": 40,
                "num_layers": 40,
                "in_dim": 20,
                "out_dim": 16,
                "mask_dim": 28
            }"#,
        )
        .unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir(root.to_path_buf()));
        let contract = crate::pipeline::route()
            .derive_memory_contract_with_overrides(
                &spec,
                RouteMemoryDerivationMode::Production,
                RouteMemoryRuntimeFacts {
                    architecture_facts_override: Some(architecture_facts_from_snapshot(
                        PROVIDER_ID,
                        root,
                        &spec,
                    )),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // `config.json: num_heads`.
                attention_heads: Some(40),
                // `Scail2Config::head_dim()` = `dim / num_heads` = 5120 / 40.
                head_dim: Some(128),
                // `config.json: num_layers`.
                transformer_blocks: Some(40),
                // `Scail2Config::patch = (1, 2, 2)` — a Rust-only field; index 1 is the spatial
                // entry.
                patch_size: Some(2),
                // `Scail2Config::vae_z_dim`.
                latent_channels: Some(16),
                // `crate::VAE_TILING` (`WanVae16::VAE_TILING`, the Wan 2.1 z16 autoencoder).
                vae_spatial_scale: Some(8),
                vae_temporal_scale: Some(4),
                // `model::BLOCK_DTYPE` (bf16).
                activation_dtype_width: Some(2),
                attention_score_budget_elements: None,
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The facts are read, not asserted: a config declaring a different depth and width publishes
        // what it actually says.
        std::fs::write(
            root.join("config.json"),
            br#"{"dim": 2048, "num_heads": 16, "num_layers": 24}"#,
        )
        .unwrap();
        let mutated = architecture_facts_from_snapshot(PROVIDER_ID, root, &spec);
        assert_eq!(mutated.attention_heads, Some(16));
        assert_eq!(mutated.head_dim, Some(128));
        assert_eq!(mutated.transformer_blocks, Some(24));

        // The registry surface names a sentinel that is not on disk.
        let weights_free = crate::pipeline::route()
            .weights_free_memory_contract(&LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            )))
            .unwrap();
        assert!(weights_free.architecture_facts.is_empty());
    }

    #[test]
    fn crossed_animation_axes_refuse_before_generation() {
        let mut wrong = request("replacement", 832, 480, 45);
        wrong.fps = Some(24);
        assert!(validate_generation_request(&wrong).is_err());
        let mut wrong = request("animation", 832, 480, 45);
        wrong.video_mode = Some("other".into());
        assert!(validate_generation_request(&wrong).is_err());
        let mut wrong = request("replacement", 832, 480, 45);
        wrong
            .conditioning
            .push(Conditioning::Mask { image: image(2, 2) });
        assert!(validate_generation_request(&wrong).is_err());
        let mut wrong = request("replacement", 832, 480, 45);
        let Conditioning::ControlClip { frames, .. } = &mut wrong.conditioning[2] else {
            unreachable!()
        };
        frames[0] = image(480, 832);
        assert!(validate_generation_request(&wrong).is_err());
        assert!(validate_generation_request(&request("replacement", 1024, 576, 45)).is_err());
    }

    pub(crate) fn write_tensor(path: &Path, name: &str, bytes: usize) {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let data = vec![9_u8; bytes];
        let view = TensorView::new(Dtype::U8, vec![bytes], &data).unwrap();
        std::fs::write(path, serialize([(name, view)], None).unwrap()).unwrap();
    }

    fn write_hybrid(path: &Path) {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let diff = vec![1_u8; 7];
        let lora = vec![2_u8; 9];
        let diff = TensorView::new(Dtype::U8, vec![7], &diff).unwrap();
        let lora = TensorView::new(Dtype::U8, vec![9], &lora).unwrap();
        std::fs::write(
            path,
            serialize([("block.diff", diff), ("block.lora_up", lora)], None).unwrap(),
        )
        .unwrap();
    }

    pub(crate) fn candle_fixture(adapter_name: Option<&str>) -> (tempfile::TempDir, LoadSpec) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join("models--SceneWorks--scail2-mlx")
            .join("snapshots")
            .join(CANONICAL_REVISION)
            .join("bf16");
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(root.join("config.json"), "{}").unwrap();
        std::fs::write(root.join("tokenizer.json"), "{}").unwrap();
        for (name, size) in [
            ("t5_encoder.safetensors", 3),
            ("clip.safetensors", 5),
            ("dit.safetensors", 7),
            ("vae.safetensors", 11),
        ] {
            write_tensor(&root.join(name), "weight", size);
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        spec.resolved_route = Some(PROVIDER_ID.to_owned());
        if let Some(name) = adapter_name {
            let adapter_path = root.join(format!("adapter-{name}.safetensors"));
            let tensor_name = match name {
                "lora" => "block.lora_up",
                "lokr" => "block.lokr_w1",
                "loha" => "block.hada_w1_a",
                "full" => "block.diff",
                "hybrid" => "block.diff_b",
                _ => unreachable!(),
            };
            if name == "hybrid" {
                write_hybrid(&adapter_path);
            } else {
                write_tensor(&adapter_path, tensor_name, 17);
            }
            spec.adapters.push(gen_core::AdapterSpec::new(
                adapter_path,
                0.5,
                if name == "lokr" || name == "loha" {
                    AdapterKind::Lokr
                } else {
                    AdapterKind::Lora
                },
            ));
        }
        let mut pins = crate::pipeline::SHARED_TIER_FILES
            .iter()
            .map(|file| gen_core::PinnedWeightsFile::pin(root.join(file)).unwrap())
            .collect::<Vec<_>>();
        pins.extend(
            spec.adapters
                .iter()
                .map(|adapter| gen_core::PinnedWeightsFile::pin(&adapter.path).unwrap()),
        );
        spec.prepare_with_file_pins(pins).unwrap();
        (temp, spec)
    }

    #[test]
    fn prepared_memory_fixture_binds_dense_bf16_and_all_adapter_kinds() {
        for adapter in [
            None,
            Some("lora"),
            Some("lokr"),
            Some("loha"),
            Some("full"),
            Some("hybrid"),
        ] {
            let (_temp, spec) = candle_fixture(adapter);
            let prepared = PreparedMemory::prepare(&spec).unwrap();
            // sc-22736: the dense-bf16 cell publishes its production identity, and an adapter
            // overlay withholds it — an overlaid run is not the cell a measurement was taken on.
            assert_eq!(
                prepared
                    .contract
                    .calibration
                    .as_ref()
                    .map(|identity| identity.fingerprint.as_str()),
                adapter
                    .is_none()
                    .then_some("scail2-14b-bf16-candle-resident-eager-v1"),
                "{adapter:?}"
            );
            assert!(prepared.contract.asset_facts.base_bytes > 0);
            assert_eq!(prepared.contract.asset_facts.overlay_bytes, 0);
            assert_eq!(
                prepared.structural_evidence.adapter_count,
                spec.adapters.len() as u32
            );
            assert_eq!(
                prepared.structural_evidence.request_transient_bytes > 0,
                adapter.is_some()
            );
        }
    }

    pub(crate) fn admitted_context(
        prepared: &PreparedMemory,
        request: &GenerationRequest,
        cache_state: gen_core::MemoryCacheState,
    ) -> MemoryRunContext {
        let selection = gen_core::MemorySelection {
            strategy: MemoryStrategy::Resident,
            parameters: gen_core::MemoryStrategyParameters::default(),
            tier: prepared.tier,
        };
        let mode = request.video_mode.as_deref().unwrap();
        MemoryRunContext {
            reference_resources: None,
            low_res_start: None,
            selection,
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            // Handshake against whatever the sealed contract publishes (sc-22736).
            calibration_fingerprint: prepared
                .contract
                .calibration
                .as_ref()
                .map(|identity| identity.fingerprint.clone())
                .unwrap_or_default(),
            load_shape: prepared.contract.load_shape,
            mode: gen_core::MemoryMode::Other(mode.to_owned()),
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: request.width,
                height: request.height,
                batch: 1,
                frames: request.frames.unwrap(),
                reference_count: 1,
            },
            overlay: Some("adapter".to_owned()),
            budget: gen_core::MemoryBudget {
                total_bytes: u64::MAX,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: prepared.contract.total_resident_bytes(),
            cache_state,
            evidence_revision: request_evidence_revision(
                &prepared.structural_evidence,
                request,
                selection,
            )
            .unwrap(),
        }
    }

    #[test]
    fn candle_safety_begin_and_registration_bind_cold_warm_identity() {
        let (_temp, spec) = candle_fixture(Some("hybrid"));
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        for mode in ["animation", "replacement"] {
            let mut req = request(mode, 832, 480, 45);
            req.seed = Some(44);
            for cache_state in [
                gen_core::MemoryCacheState::Cold,
                gen_core::MemoryCacheState::Warm,
            ] {
                let context = admitted_context(&prepared, &req, cache_state);
                assert_eq!(
                    safety_check(&prepared, &context),
                    MemorySafetyDecision::Accept
                );
                let mut handle = prepare_execution(&prepared, Device::Cpu, &context)
                    .unwrap()
                    .unwrap();
                let mut exact = req.clone();
                handle.apply_to_request(&mut exact).unwrap();
                handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
            }
        }
        let req = request("replacement", 832, 480, 45);
        let context = admitted_context(&prepared, &req, gen_core::MemoryCacheState::Cold);
        let mut wrong_contract = prepared.contract.clone();
        wrong_contract.asset_facts.base_bytes += 1;
        assert!(matches!(
            (MEMORY_REGISTRATION.safety_check)(&spec, &wrong_contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// The admitted identity must bind the carrier's *bytes*, not just its declared `WxH`. The
    /// provider used to lift the source digest straight out of the revision it was checking, so a
    /// request with identical geometry but different pixel content validated against another
    /// request's admission.
    #[test]
    fn crossed_carrier_pixels_refuse_the_admitted_identity() {
        let (_temp, spec) = candle_fixture(None);
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        let admitted = request("animation", 832, 480, 45);
        let context = admitted_context(&prepared, &admitted, gen_core::MemoryCacheState::Cold);

        // Same mode, geometry, frame count and declared sizes — only the pixels differ.
        let mut crossed = admitted.clone();
        let Conditioning::ControlClip { frames, .. } = &mut crossed.conditioning[2] else {
            unreachable!()
        };
        frames[0] = tinted_image(832, 480, 9);
        assert_eq!(
            crossed
                .scail2_animation_conditioning()
                .unwrap()
                .identity_shape("animation")
                .unwrap(),
            admitted
                .scail2_animation_conditioning()
                .unwrap()
                .identity_shape("animation")
                .unwrap(),
            "the crossed carrier must be shape-identical, or this proves nothing"
        );
        assert_ne!(
            carrier_source_digest(&crossed).unwrap(),
            carrier_source_digest(&admitted).unwrap()
        );

        let mut handle = prepare_execution(&prepared, Device::Cpu, &context)
            .unwrap()
            .unwrap();
        let mut crossed_handle_request = crossed.clone();
        assert!(handle
            .apply_to_request(&mut crossed_handle_request)
            .is_err());
        handle.apply_to_request(&mut admitted.clone()).unwrap();

        // ... and the executing generate must consult the admitted handle, not just the handle's
        // own `apply_to_request`.
        let mut executing = crossed;
        executing.memory = Some(gen_core::GenerationMemory::default());
        assert!(validate_active_request(&prepared, &executing).is_err());
        let mut exact = admitted;
        exact.memory = Some(gen_core::GenerationMemory::default());
        validate_active_request(&prepared, &exact).unwrap();
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();

        // The handle is closed: the same request no longer executes under a stale admission.
        assert!(validate_active_request(&prepared, &exact).is_err());
        // A request that asks for no memory at all is not gated by the execution handle.
        let plain = request("animation", 832, 480, 45);
        assert!(plain.memory.is_none());
        validate_active_request(&prepared, &plain).unwrap();

        // Repeat the identity-binding and Drop cleanup verification for `prepare_execution`.
        let mut handle = prepare_execution(&prepared, Device::Cpu, &context)
            .unwrap()
            .unwrap();
        let mut crossed_handle_request = executing;
        assert!(handle
            .apply_to_request(&mut crossed_handle_request)
            .is_err());
        let mut admitted_handle_request = exact.clone();
        handle
            .apply_to_request(&mut admitted_handle_request)
            .unwrap();
        let mut memory_managed = admitted_handle_request.clone();
        memory_managed.memory = Some(gen_core::GenerationMemory::default());
        validate_active_request(&prepared, &memory_managed).unwrap();
        drop(handle);
        assert!(validate_active_request(&prepared, &memory_managed).is_err());
    }

    /// A declared `WxH` with an empty or short buffer is not a carrier.
    #[test]
    fn carrier_images_must_carry_exact_rgb8_bytes() {
        validate_generation_request(&request("animation", 832, 480, 45)).unwrap();
        for index in [0_usize, 1] {
            let mut empty = request("animation", 832, 480, 45);
            match &mut empty.conditioning[index] {
                Conditioning::Reference { image, .. } | Conditioning::Mask { image } => {
                    image.pixels.clear();
                }
                _ => unreachable!(),
            }
            assert!(validate_generation_request(&empty).is_err(), "{index}");
        }
        let mut short_frame = request("animation", 832, 480, 45);
        let Conditioning::ControlClip { frames, mask, .. } = &mut short_frame.conditioning[2]
        else {
            unreachable!()
        };
        frames[3].pixels.truncate(832 * 480 * 3 - 1);
        let _ = mask;
        assert!(validate_generation_request(&short_frame).is_err());
        let mut empty_mask = request("animation", 832, 480, 45);
        let Conditioning::ControlClip { mask, .. } = &mut empty_mask.conditioning[2] else {
            unreachable!()
        };
        mask[2].pixels.clear();
        assert!(validate_generation_request(&empty_mask).is_err());
    }

    #[test]
    fn candle_receipt_refuses_base_and_adapter_mutation() {
        let (_temp, spec) = candle_fixture(Some("loha"));
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        std::fs::write(&spec.adapters[0].path, b"mutated").unwrap();
        assert!(prepared.ensure_unchanged(&spec.adapters).is_err());

        let (_temp, base_spec) = candle_fixture(None);
        let base_prepared = PreparedMemory::prepare(&base_spec).unwrap();
        let root = match &base_spec.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        std::fs::write(root.join("dit.safetensors"), b"mutated").unwrap();
        assert!(base_prepared.ensure_unchanged(&base_spec.adapters).is_err());
    }

    /// The MLX peer's bf16 production string, repeated here as a literal on purpose.
    ///
    /// `mlx-gen-scail2` is not a dependency of this crate (and cannot be — it does not build off
    /// macOS), so the only way to prove the two lanes do not collide is to name the peer's string
    /// and assert the inequality. If the peer's string ever changes, this literal must be updated
    /// in the same commit, which is exactly the review the collision deserves.
    const MLX_PEER_BF16_FINGERPRINT: &str = "scail2-14b-bf16-mlx-resident-eager-v1";

    /// The Candle bf16 cell names its own lane, and never the MLX peer's.
    ///
    /// Both lanes seal receipts over the *same* `SceneWorks/scail2-mlx@<rev>/bf16` snapshot, so a
    /// backend-free identity would let a Candle measurement be read as MLX evidence.
    #[test]
    fn the_candle_bf16_identity_names_its_lane_and_never_collides_with_the_mlx_peer() {
        let bf16 = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        };
        let published = production_calibration_fingerprint(bf16).unwrap();
        assert_eq!(published, "scail2-14b-bf16-candle-resident-eager-v1");
        assert_ne!(published, MLX_PEER_BF16_FINGERPRINT);
        assert!(published.contains(CALIBRATION_BACKEND));

        // A weights-free witness reads no artifact, so it must not be able to publish a production
        // string.
        let (_temp, spec) = candle_fixture(None);
        let free = crate::pipeline::route()
            .weights_free_memory_contract(&spec)
            .unwrap();
        let free_fingerprint = free.calibration.as_ref().unwrap().fingerprint.clone();
        assert_eq!(free_fingerprint, WEIGHTS_FREE_CALIBRATION_FINGERPRINT);
        assert_ne!(free_fingerprint, published);
        assert_ne!(free_fingerprint, MLX_PEER_BF16_FINGERPRINT);
    }

    /// A group-64 MLX-affine packed DiT with one packed projection and one dense residual leaf —
    /// the layout `SceneWorks/scail2-mlx`'s `q4` / `q8` tiers ship.
    fn write_packed_dit(path: &Path, quant: Quant) {
        use safetensors::{serialize, tensor::TensorView, Dtype};

        // One group of 64 inputs across two rows: 128 elements, block-aligned for GGUF's 32.
        let rows = 2_usize;
        let groups = 1_usize;
        let code_cols = groups * 64 * quant.bits() as usize / 32;
        let weight = vec![0_u8; rows * code_cols * 4];
        let affine = vec![0_u8; rows * groups * 4];
        let bias = vec![0_u8; rows * 4];
        let weight = TensorView::new(Dtype::U32, vec![rows, code_cols], &weight).unwrap();
        let scales = TensorView::new(Dtype::F32, vec![rows, groups], &affine).unwrap();
        let biases = TensorView::new(Dtype::F32, vec![rows, groups], &affine).unwrap();
        let dense = TensorView::new(Dtype::F32, vec![rows], &bias).unwrap();
        std::fs::write(
            path,
            serialize(
                [
                    ("proj.weight", weight),
                    ("proj.scales", scales),
                    ("proj.biases", biases),
                    ("proj.bias", dense),
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
    }

    /// The dense DiT is priced at the dtype each leaf is held in: bf16 for the block projections and
    /// their qk-norms, f32 for the AdaLN table, `norm3` and everything outside the blocks. A packed
    /// block's dense bias follows the same rule.
    #[test]
    fn dit_bytes_follow_the_dtype_each_leaf_is_held_in() {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("dit.safetensors");
        let data = vec![0_u8; 8 * 2];
        let leaf = || TensorView::new(Dtype::BF16, vec![8], &data).unwrap();
        let at_block_dtype = [
            "blocks.0.self_attn.q.weight",
            "blocks.0.self_attn.norm_q.weight",
            "blocks.0.cross_attn.k_img.bias",
            "blocks.0.ffn.2.weight",
        ];
        let at_f32 = [
            "blocks.0.modulation",
            "blocks.0.norm3.weight",
            "blocks.0.norm3.bias",
            "patch_embedding.weight",
            "head.modulation",
        ];
        let tensors = at_block_dtype
            .iter()
            .chain(&at_f32)
            .map(|name| (*name, leaf()));
        std::fs::write(&path, serialize(tensors, None).unwrap()).unwrap();
        assert_eq!(
            dense_dit_bytes(&path).unwrap(),
            (at_block_dtype.len() * 8 * 2 + at_f32.len() * 8 * 4) as u64
        );

        let blocks = vec![0_u8; 2 * 34];
        let bias = vec![0_u8; 2 * 2];
        let packed = [
            (
                "blocks.0.ffn.0.weight",
                TensorView::new(Dtype::U8, vec![2, 1, 34], &blocks).unwrap(),
            ),
            (
                "blocks.0.ffn.0.bias",
                TensorView::new(Dtype::BF16, vec![2], &bias).unwrap(),
            ),
        ];
        std::fs::write(&path, serialize(packed, None).unwrap()).unwrap();
        let widths = candle_gen::quant::stored_ggml::StoredGgmlWidths::uniform(8);
        assert_eq!(
            packed_dit_bytes(&path, Quant::Q8, &widths).unwrap(),
            2 * 34 + 2 * 2
        );
    }

    /// SW-7285: a stored-GGML DiT prices each stored block at its own stored bytes (the resident
    /// GGUF weight, never a float width) and refuses blocks of the other width or stored both ways.
    #[test]
    fn packed_dit_bytes_prices_stored_ggml_blocks_at_their_stored_bytes() {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let temp = tempfile::tempdir().unwrap();
        for (quant, block, other) in [(Quant::Q4, 20_usize, Quant::Q8), (Quant::Q8, 34, Quant::Q4)]
        {
            let path = temp.path().join(format!("stored-{block}.safetensors"));
            let (rows, blocks) = (2_usize, 2_usize);
            let weight = vec![0_u8; rows * blocks * block];
            let bias = vec![0_u8; rows * 4];
            let write = |extra: bool| {
                let mut tensors = vec![
                    (
                        "proj.weight",
                        TensorView::new(Dtype::U8, vec![rows, blocks, block], &weight).unwrap(),
                    ),
                    (
                        "proj.bias",
                        TensorView::new(Dtype::F32, vec![rows], &bias).unwrap(),
                    ),
                ];
                if extra {
                    tensors.push((
                        "proj.scales",
                        TensorView::new(Dtype::F32, vec![rows, 1], &bias[..rows * 4]).unwrap(),
                    ));
                }
                std::fs::write(&path, serialize(tensors, None).unwrap()).unwrap();
            };
            let uniform = |q: Quant| {
                candle_gen::quant::stored_ggml::StoredGgmlWidths::uniform(q.bits() as usize)
            };
            write(false);
            assert_eq!(
                packed_dit_bytes(&path, quant, &uniform(quant)).unwrap(),
                (rows * blocks * block + rows * 4) as u64,
                "stored blocks at their bytes + the F32 bias"
            );
            assert!(packed_dit_bytes(&path, other, &uniform(other)).is_err());
            if quant == Quant::Q8 {
                // A Q4 marker that declares `proj` as a Q8_0 override admits these blocks and
                // prices them at their own 34-byte blocks; the same marker miscounted refuses.
                let declared = |count: usize| {
                    candle_gen::quant::stored_ggml::StoredGgmlWidths::from_config(
                        &serde_json::json!({"quantization": {"bits": 4, "storage": "ggml",
                            "overrides": [{"pattern": "^proj$", "bits": 8, "count": count}]}}),
                    )
                    .unwrap()
                    .unwrap()
                };
                assert_eq!(
                    packed_dit_bytes(&path, Quant::Q4, &declared(1)).unwrap(),
                    (rows * blocks * block + rows * 4) as u64
                );
                assert!(packed_dit_bytes(&path, Quant::Q4, &declared(2)).is_err());
            }
            write(true);
            assert!(
                packed_dit_bytes(&path, quant, &uniform(quant)).is_err(),
                "stored both ways"
            );
        }
    }

    /// A canonical packed-tier fixture: the `q4` / `q8` sibling of [`candle_fixture`].
    fn candle_packed_fixture(quant: Quant) -> (tempfile::TempDir, LoadSpec) {
        candle_packed_fixture_at(quant, CANONICAL_SOURCES.primary)
    }

    /// [`candle_packed_fixture`] under the HF-cache layout of `source`.
    fn candle_packed_fixture_at(
        quant: Quant,
        source: SceneWorksSnapshot,
    ) -> (tempfile::TempDir, LoadSpec) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join(source.hf_cache_dir())
            .join("snapshots")
            .join(source.revision)
            .join(tier_directory(Some(quant)));
        std::fs::create_dir_all(&root).unwrap();
        std::fs::write(
            root.join("config.json"),
            format!(
                r#"{{"quantization":{{"bits":{},"group_size":64}}}}"#,
                quant.bits()
            ),
        )
        .unwrap();
        std::fs::write(root.join("tokenizer.json"), "{}").unwrap();
        for (name, size) in [
            ("t5_encoder.safetensors", 3),
            ("clip.safetensors", 5),
            ("vae.safetensors", 11),
        ] {
            write_tensor(&root.join(name), "weight", size);
        }
        write_packed_dit(&root.join("dit.safetensors"), quant);
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone())).with_quant(quant);
        spec.resolved_route = Some(PROVIDER_ID.to_owned());
        let pins = crate::pipeline::SHARED_TIER_FILES
            .iter()
            .map(|file| gen_core::PinnedWeightsFile::pin(root.join(file)).unwrap())
            .collect::<Vec<_>>();
        spec.prepare_with_file_pins(pins).unwrap();
        (temp, spec)
    }

    /// sc-22736: every SHIPPED Candle SCAIL-2 tier seals a receipt and publishes its own identity,
    /// the packed DiT is priced as GGUF blocks plus F32 dense residual, and the three strings are
    /// pairwise distinct.
    ///
    /// Before this story `production_calibration_fingerprint` minted only the bf16 string and
    /// `ArtifactReceipt::capture` refused any packed marker, so the two cells this lane RENDERS
    /// (`resolve_candle_scail2_tier` accepts `advanced.mlxQuantize` 4 and 8) had no identity for an
    /// anchor to bind.
    ///
    /// Mutation that fails this: pricing the packed DiT with `component_bytes` (the dense
    /// `materialized_bytes(4)` path) — the q4 and q8 transformer bytes then equal each other and
    /// the ordering assertion below fires.
    #[test]
    fn every_shipped_candle_tier_seals_a_receipt_and_publishes_its_own_identity() {
        let mut published: Vec<(String, String)> = Vec::new();
        let mut transformer_bytes = Vec::new();

        let (_dense_temp, dense_spec) = candle_fixture(None);
        let dense = PreparedMemory::prepare(&dense_spec).expect("dense bf16 seals");
        published.push((
            "bf16".to_owned(),
            dense
                .contract
                .calibration
                .as_ref()
                .expect("bf16 publishes")
                .fingerprint
                .clone(),
        ));

        for quant in [Quant::Q4, Quant::Q8] {
            let (_temp, spec) = candle_packed_fixture(quant);
            let prepared = PreparedMemory::prepare(&spec)
                .unwrap_or_else(|error| panic!("{quant:?} must seal: {error}"));
            assert_eq!(
                prepared.tier.quant,
                Some(quant),
                "{quant:?}: the tier is the artifact's"
            );
            let fingerprint = prepared
                .contract
                .calibration
                .as_ref()
                .unwrap_or_else(|| panic!("{quant:?} publishes an identity"))
                .fingerprint
                .clone();
            assert_eq!(
                fingerprint,
                format!(
                    "scail2-14b-{}-candle-resident-eager-v1",
                    tier_directory(Some(quant))
                )
            );
            transformer_bytes.push(prepared.contract.asset_facts.transformer_bytes);
            published.push((tier_directory(Some(quant)).to_owned(), fingerprint));
        }

        // 128 elements = 4 GGUF blocks; Q4_1 is 20 bytes a block and Q8_0 is 34, and both carry the
        // same 8-byte F32 dense bias. The affine scales/biases are consumed by the repack.
        assert_eq!(transformer_bytes, vec![4 * 20 + 8, 4 * 34 + 8]);

        for (index, (tier, fingerprint)) in published.iter().enumerate() {
            for (other_tier, other) in &published[index + 1..] {
                assert_ne!(
                    fingerprint, other,
                    "{tier} and {other_tier} share one identity"
                );
            }
        }
        // And the whole set stays out of the weights-free namespace and off the MLX peer's strings.
        for (_, fingerprint) in &published {
            assert_ne!(fingerprint, WEIGHTS_FREE_CALIBRATION_FINGERPRINT);
            assert!(fingerprint.contains(CALIBRATION_BACKEND));
        }
    }

    /// A request tier that disagrees with the artifact is refused by name, on both sides of the
    /// disagreement — the same refusal `pipeline::load` makes, so admission cannot admit a load the
    /// loader will reject.
    #[test]
    fn a_crossed_request_and_artifact_tier_is_refused_by_name() {
        // A packed root opened as dense.
        let (_temp, spec) = candle_packed_fixture(Quant::Q4);
        let mut dense_request = spec.clone();
        dense_request.quantize = None;
        let error = PreparedMemory::prepare(&dense_request)
            .expect_err("a q4 root opened as dense must be refused")
            .to_string();
        assert!(error.contains("does not match the snapshot"), "{error}");

        // A packed root opened as the OTHER packed tier.
        let mut crossed = spec.clone();
        crossed.quantize = Some(Quant::Q8);
        let error = PreparedMemory::prepare(&crossed)
            .expect_err("a q4 root opened as q8 must be refused")
            .to_string();
        assert!(error.contains("does not match the snapshot"), "{error}");

        // A dense root opened as packed.
        let (_dense_temp, dense_spec) = candle_fixture(None);
        let mut packed_request = dense_spec.clone();
        packed_request.quantize = Some(Quant::Q4);
        let error = PreparedMemory::prepare(&packed_request)
            .expect_err("a dense root opened as q4 must be refused")
            .to_string();
        assert!(error.contains("does not match the snapshot"), "{error}");

        // And a packed root under the WRONG canonical tier directory is not a cell of the table.
        let (temp, _unused) = candle_packed_fixture(Quant::Q4);
        let q4 = temp
            .path()
            .join("models--SceneWorks--scail2-mlx")
            .join("snapshots")
            .join(CANONICAL_REVISION)
            .join("q4");
        let renamed = q4.with_file_name("bf16");
        std::fs::rename(&q4, &renamed).unwrap();
        let mut moved = LoadSpec::new(WeightsSource::Dir(renamed)).with_quant(Quant::Q4);
        moved.resolved_route = Some(PROVIDER_ID.to_owned());
        assert!(PreparedMemory::prepare(&moved).is_err());
    }

    /// SW-7285: a q4/q8 root binds to the exact MLX re-host or its exact published Candle twin,
    /// and the sealed structural evidence names the bound one. The twin never stands in for the
    /// dense tier, repository and revision never cross, and any other repository or revision stays
    /// refused. Path parsing plus header-only fixtures; no model compute.
    #[test]
    fn canonical_identity_admits_the_mlx_rehost_and_its_published_candle_twin() {
        let mlx = CANONICAL_SOURCES.primary;
        let twin = CANONICAL_SOURCES.candle_twin.expect("published twin");
        assert_eq!(
            format!("SceneWorks/{}", mlx.repository),
            CANONICAL_REPOSITORY
        );
        assert_eq!(twin.repository, "scail2-candle");
        let hf = |repository_dir: &str, revision: &str, tier: &str| {
            PathBuf::from("hub")
                .join(repository_dir)
                .join("snapshots")
                .join(revision)
                .join(tier)
        };
        for quant in [Quant::Q4, Quant::Q8] {
            let tier = tier_directory(Some(quant));
            for source in [mlx, twin] {
                assert_eq!(
                    canonical_artifact_path(
                        &hf(&source.hf_cache_dir(), source.revision, tier),
                        Some(quant)
                    ),
                    Some(source)
                );
                assert_eq!(
                    canonical_artifact_path(
                        &PathBuf::from("app")
                            .join(source.app_cache_dir())
                            .join(source.revision)
                            .join(tier),
                        Some(quant)
                    ),
                    Some(source)
                );
            }
            for crossed in [
                hf(&twin.hf_cache_dir(), mlx.revision, tier),
                hf(&mlx.hf_cache_dir(), twin.revision, tier),
                hf(&twin.hf_cache_dir(), &"0".repeat(40), tier),
                hf(
                    "models--SceneWorks--scail2-candle-ggml",
                    twin.revision,
                    tier,
                ),
                hf("models--SceneWorks--krea-2-raw-candle", twin.revision, tier),
            ] {
                assert_eq!(
                    canonical_artifact_path(&crossed, Some(quant)),
                    None,
                    "{crossed:?}"
                );
            }
        }
        assert_eq!(
            canonical_artifact_path(&hf(&mlx.hf_cache_dir(), mlx.revision, "bf16"), None),
            Some(mlx)
        );
        assert_eq!(
            canonical_artifact_path(&hf(&twin.hf_cache_dir(), twin.revision, "bf16"), None),
            None
        );

        // The receipt a twin-bound load seals names the twin; the MLX one still names the MLX
        // re-host, byte for byte as before.
        for (source, expected) in [
            (mlx, CANONICAL_REPOSITORY.to_owned()),
            (twin, "SceneWorks/scail2-candle".to_owned()),
        ] {
            let (_temp, spec) = candle_packed_fixture_at(Quant::Q4, source);
            let prepared = PreparedMemory::prepare(&spec).unwrap();
            assert_eq!(prepared.structural_evidence.repository, expected);
            assert_eq!(prepared.structural_evidence.revision, source.revision);
        }
    }

    #[test]
    fn measured_load_shapes_bind_distinct_native_receipts_and_admit_full_optimization() {
        let request = request("animation", 832, 480, 45);
        for (tier, quant) in [
            ("bf16", None),
            ("q4", Some(Quant::Q4)),
            ("q8", Some(Quant::Q8)),
        ] {
            let (_temp, spec) = match quant {
                Some(quant) => candle_packed_fixture(quant),
                None => candle_fixture(None),
            };
            let eager = PreparedMemory::prepare(&spec).unwrap();
            let deferred_spec = spec.with_load_shape(LoadShape::DeferredMaterialization);
            let deferred = PreparedMemory::prepare(&deferred_spec).unwrap();
            for (memory, shape, composition) in [
                (&eager, LoadShape::EagerMaterialization, "resident-eager"),
                (&deferred, LoadShape::DeferredMaterialization, "deferred"),
            ] {
                let identity = memory.contract.calibration.as_ref().unwrap();
                assert_eq!(
                    identity.fingerprint,
                    format!("scail2-14b-{tier}-candle-{composition}-v1")
                );
                assert_eq!(identity.load_shape, shape);
                assert_eq!(memory.structural_evidence.load_shape, shape);
                assert_eq!(memory.structural_evidence.variant, tier);
                assert_eq!(memory.structural_evidence.tier, memory.tier);
            }
            assert_ne!(
                eager.structural_evidence.receipt_sha256,
                deferred.structural_evidence.receipt_sha256
            );
            assert_eq!(eager.contract.asset_facts, deferred.contract.asset_facts);
            let mut context =
                admitted_context(&deferred, &request, gen_core::MemoryCacheState::Cold);
            context.overlay = None;
            context.selection.strategy = MemoryStrategy::BoundedTransformerResidency;
            context.selection.parameters = gen_core::MemoryStrategyParameters {
                stage_residency: Some(true),
                decode_tile_edge: Some(192),
                decode_overlap: Some(64),
                attention_chunk_size: Some(16_777_216),
                transformer_window_size: Some(1),
                transformer_window_component: Some(gen_core::TransformerComponent::Dit),
            };
            context.optimization_authority = gen_core::MemoryOptimizationAuthority::Calibrated;
            context.evidence_revision = request_evidence_revision(
                &deferred.structural_evidence,
                &request,
                context.selection,
            )
            .unwrap();
            assert!(matches!(
                safety_check(&deferred, &context),
                MemorySafetyDecision::Accept
            ));
            assert!(!matches!(
                safety_check(&eager, &context),
                MemorySafetyDecision::Accept
            ));
            context.calibration_fingerprint = eager.contract.calibration.unwrap().fingerprint;
            assert!(!matches!(
                safety_check(&deferred, &context),
                MemorySafetyDecision::Accept
            ));
        }
    }

    /// sc-27307: every production calibration fingerprint, byte for byte, pinned before the table
    /// conversion and after it.
    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let tier = |quant| MemoryNumericTier {
            precision: gen_core::Precision::Bf16,
            quant,
            component_precision_floors: &[],
        };
        for (quant, expected) in [
            (None, Some("scail2-14b-bf16-candle-resident-eager-v1")),
            (
                Some(gen_core::Quant::Q4),
                Some("scail2-14b-q4-candle-resident-eager-v1"),
            ),
            (
                Some(gen_core::Quant::Q8),
                Some("scail2-14b-q8-candle-resident-eager-v1"),
            ),
            (Some(gen_core::Quant::Nvfp4), None),
            (Some(gen_core::Quant::Fp8Rowwise), None),
        ] {
            assert_eq!(
                production_calibration_fingerprint(tier(quant)).as_deref(),
                expected,
                "{quant:?}"
            );
        }
    }
}
