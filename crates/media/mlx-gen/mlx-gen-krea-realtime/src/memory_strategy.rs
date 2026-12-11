//! Provider-owned resident memory facts for Krea Realtime I2V/V2V (SC-20770/SC-20771).
//!
//! Krea's currently selectable ladder is intentionally resident-only. The bounded causal cache,
//! automatic VAE tiling, and loader staging are unconditional implementation details, not request
//! strategies, so they remain `Missing`. This module nevertheless publishes exact, non-zero facts
//! before construction so the caller can reject an impossible resident load instead of discovering
//! it after Metal allocation has begun.

use std::path::{Path, PathBuf};

#[allow(unused_imports)]
use mlx_gen::gen_core::{
    default_memory_strategy_safety_check, standard_memory_strategy_safety_check, ArtifactSeal,
    ComponentLifetimes, MemoryAssetFacts, MemoryCalibrationIdentity, MemoryComponentKind,
    MemoryComponentResidency, MemoryExecutionRegistration, MemoryFormulaVariable,
    MemoryLifecycleCapabilities, MemoryNumericTier, MemoryPhase, MemoryProviderContract,
    MemoryRegistration, MemoryResidentComponent, MemoryRunContext, MemoryRunHandle,
    MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSource,
    RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule, RouteFormulaEnvelopeMode,
    RouteMemoryArchitectureSpec, RouteMemoryBackendSpec, RouteMemoryContractSpec,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease, RouteWindowOverlayPolicy,
    RouteWindowSequentialOffload, TransformerComponent,
};
use mlx_gen::{Error, LoadSpec, Result, WeightsSource};
use sha2::{Digest, Sha256};

use crate::MODEL_ID;

const CONFIG: &str = "config.json";
const TEXT_ENCODER: &str = "t5_encoder.safetensors";
const TOKENIZER: &str = "tokenizer.json";
const VAE: &str = "vae.safetensors";
const DIT: &str = "dit.safetensors";
const TRANSFORMER: &str = "transformer";
/// Cross-repository ABI domain used by the provider and the SceneWorks worker when sealing the
/// same direct-file/adapter receipt. Keep this public so paired fixtures can name the authoritative
/// provider spelling instead of reviving an I2V-only predecessor.
pub const ARTIFACT_RECEIPT_DOMAIN: &str = "krea-realtime-video-resident-v3";
/// Cross-repository ABI domain for the request envelope carrying that artifact receipt.
pub const REQUEST_RECEIPT_DOMAIN: &str = "provider-resident-video-request-v3";
pub const CANONICAL_REPOSITORY: &str = "SceneWorks/krea-realtime-14b-mlx";
pub const CANONICAL_REVISION: &str = "e68e9a3d98187fdf6936838ffcf6df5aa48d6626";
/// Static-behavior identity family published by the weights-free registry declaration surface.
///
/// This seam opens no file, so it can only describe *behavior* — the resident-only rung set this
/// provider declares for a given requested tier and residency policy. It is deliberately a
/// different family from [`production_calibration_fingerprint`], whose strings name the resident
/// ladder measured against a real artifact on disk; nothing weights-free may ever produce one of
/// those.
pub const STATIC_BEHAVIOR_FINGERPRINT: &str = "krea-realtime-14b-mlx-registry-behavior-v1";
const PACKED_FILES: &[&str] = &[CONFIG, DIT, TEXT_ENCODER, TOKENIZER, VAE];
const BF16_FILES: &[&str] = &[
    CONFIG,
    TEXT_ENCODER,
    TOKENIZER,
    VAE,
    "transformer/dit-00001-of-00007.safetensors",
    "transformer/dit-00002-of-00007.safetensors",
    "transformer/dit-00003-of-00007.safetensors",
    "transformer/dit-00004-of-00007.safetensors",
    "transformer/dit-00005-of-00007.safetensors",
    "transformer/dit-00006-of-00007.safetensors",
    "transformer/dit-00007-of-00007.safetensors",
];

#[derive(Debug)]
struct PhysicalFile {
    logical_bytes: u64,
    content_digest: String,
}

fn root(spec: &LoadSpec) -> Result<&Path> {
    match &spec.weights {
        WeightsSource::Dir(path) => Ok(path),
        WeightsSource::File(_) => Err(Error::Unsupported(
            "krea_realtime_14b resident facts require the exact tier directory".to_owned(),
        )),
    }
}

fn collect_files(root: &Path, dir: &Path, files: &mut Vec<String>) -> Result<()> {
    for entry in
        std::fs::read_dir(dir).map_err(|error| Error::Msg(format!("{}: {error}", dir.display())))?
    {
        let entry = entry.map_err(|error| Error::Msg(error.to_string()))?;
        let path = entry.path();
        let ty = entry
            .file_type()
            .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))?;
        if ty.is_dir() {
            collect_files(root, &path, files)?;
        } else if ty.is_file() || ty.is_symlink() {
            let relative = path.strip_prefix(root).map_err(|_| {
                Error::Unsupported(format!("{MODEL_ID}: inventory escaped tier root"))
            })?;
            if !path.is_file() {
                return Err(Error::Unsupported(format!(
                    "{MODEL_ID}: inventory entry is not a readable file: {}",
                    path.display()
                )));
            }
            files.push(relative.to_string_lossy().replace('\\', "/"));
        } else {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: unsupported inventory entry: {}",
                path.display()
            )));
        }
    }
    Ok(())
}

fn required_direct_files(root: &Path, resolved_tier: &str) -> Result<Vec<PathBuf>> {
    let expected = if resolved_tier == "bf16" {
        BF16_FILES
    } else {
        PACKED_FILES
    };
    let mut actual = Vec::new();
    collect_files(root, root, &mut actual)?;
    actual.sort();
    let mut expected_sorted = expected
        .iter()
        .map(|item| (*item).to_owned())
        .collect::<Vec<_>>();
    expected_sorted.sort();
    if actual != expected_sorted {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: incomplete or extra tier inventory (expected {expected_sorted:?}, got {actual:?})"
        )));
    }
    Ok(expected
        .iter()
        .map(|relative| root.join(relative))
        .collect())
}

/// Logical tensor bytes of one safetensors file, from the shared header validation
/// (`gen_core::weightsmeta`: bounded header, checked shape x dtype widths, contiguous payload that
/// exactly covers the file). Krea additionally refuses an empty file and a zero-byte tensor.
fn logical_bytes(path: &Path) -> Result<u64> {
    let invalid = |reason: String| {
        Error::Unsupported(format!(
            "{MODEL_ID}: invalid safetensors {}: {reason}",
            path.display()
        ))
    };
    let layout = mlx_gen::gen_core::weightsmeta::safetensors_file_tensor_locations(path)
        .map_err(|error| invalid(error.to_string()))?;
    if layout.tensors.is_empty()
        || layout
            .tensors
            .iter()
            .any(|tensor| tensor.header.data_bytes == 0)
    {
        return Err(invalid("empty file or zero-byte tensor".to_owned()));
    }
    layout
        .tensors
        .iter()
        .try_fold(0_u64, |sum, tensor| {
            sum.checked_add(tensor.header.data_bytes)
        })
        .ok_or_else(|| Error::Unsupported(format!("{MODEL_ID}: logical tensor byte overflow")))
}

/// Whole-file SHA-256 through the shared [`ArtifactSeal`]: read once per file identity and
/// reused (after a stat-level replacement check) by every later receipt of the same file.
fn content_digest(path: &Path) -> Result<String> {
    Ok(mlx_gen::gen_core::snapshot_inventory::hex_lower(
        &ArtifactSeal::pin(path)?.content_or_identity_digest(),
    ))
}

fn inspect_file(path: &Path) -> Result<PhysicalFile> {
    let logical_bytes = if path.extension().is_some_and(|ext| ext == "safetensors") {
        logical_bytes(path)?
    } else {
        let size = std::fs::metadata(path)
            .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))?
            .len();
        if size == 0 {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: direct artifact file is empty: {}",
                path.display()
            )));
        }
        0
    };
    Ok(PhysicalFile {
        logical_bytes,
        content_digest: content_digest(path)?,
    })
}

fn tier(spec: &LoadSpec, root: &Path) -> Result<&'static str> {
    let config = crate::KreaRealtimeConfig::from_model_dir(root)?;
    match (
        config.wan.quantization.map(|quant| quant.bits),
        spec.quantize,
    ) {
        (Some(4), None | Some(mlx_gen::Quant::Q4)) => Ok("q4"),
        (Some(8), None | Some(mlx_gen::Quant::Q8)) => Ok("q8"),
        (Some(bits), _) => Err(Error::Unsupported(format!(
            "{MODEL_ID}: unsupported or crossed packed tier Q{bits}"
        ))),
        (None, Some(mlx_gen::Quant::Q4)) => Ok("q4"),
        (None, Some(mlx_gen::Quant::Q8)) => Ok("q8"),
        (None, None) => Ok("bf16"),
        (None, Some(other)) => Err(Error::Unsupported(format!(
            "{MODEL_ID}: unsupported load-time tier {other:?}"
        ))),
    }
}

/// Provider-owned numeric tier for the exact prepared Krea directory. Packed q4/q8 snapshots carry
/// `quantize=None` in the load spec, so worker admission must not infer bf16 from that field.
pub fn resolved_numeric_tier(spec: &LoadSpec) -> Result<mlx_gen::gen_core::MemoryNumericTier> {
    let root = root(spec)?;
    let quant = match tier(spec, root)? {
        "q4" => Some(mlx_gen::Quant::Q4),
        "q8" => Some(mlx_gen::Quant::Q8),
        "bf16" => None,
        _ => unreachable!("tier() returns only the canonical matrix"),
    };
    Ok(mlx_gen::gen_core::MemoryNumericTier {
        precision: mlx_gen::Precision::Bf16,
        quant,
        component_precision_floors: &[],
    })
}

/// Production calibration identity table of the Krea Realtime 14B resident ladder, keyed on
/// (provider, artifact tier).
///
/// Every shipped cell is `krea-realtime-14b-<tier>-mlx-resident-ladder-v1` for `tier` in
/// `bf16`/`q4`/`q8`; there is no pre-existing measured string for this provider to preserve, so
/// the three cells are uniform. A provider id other than [`MODEL_ID`] has no cell.
///
/// Offload policy and load shape are deliberately not inputs: the identity names the artifact the
/// evidence was captured against, and [`MemoryCalibrationIdentity::load_shape`] carries the
/// materialization axis separately.
///
/// This is the table, not the binding. The `tier` here is a caller-supplied label; only
/// [`production_calibration_identity`] — which proves the tier against the packed marker in the
/// snapshot's own `config.json` — may turn one of these strings into a contract identity.
pub fn production_calibration_fingerprint(provider_id: &str, tier: &str) -> Option<String> {
    if !matches!(tier, "bf16" | "q4" | "q8") {
        return None;
    }
    MEMORY_PROFILE.fingerprint?.fingerprint(provider_id, tier)
}

/// The Krea Realtime MLX memory profile (sc-27307). Only the fingerprint spelling is profile data:
/// admission re-derives the expected contract from the `LoadSpec` and binds the sealed artifact and
/// request receipts, state a profile gate deliberately cannot see.
const MEMORY_PROFILE: mlx_gen::gen_core::ProviderMemoryProfile =
    mlx_gen::gen_core::ProviderMemoryProfile {
        fingerprint: Some(mlx_gen::gen_core::MemoryFingerprintTable {
            template: "{route}-{tier}-mlx-resident-ladder-v1",
            routes: &[(MODEL_ID, "krea-realtime-14b")],
            pins: &[],
        }),
        ..mlx_gen::gen_core::ProviderMemoryProfile::STANDARD
    };

/// The production identity of `spec`, bound to the tier of the artifact actually on disk.
///
/// Fail-closed in every direction, and never an error: a file-backed source, a directory that is
/// not materialized, a snapshot whose packed `quantization.bits` crosses `LoadSpec::quantize`, or
/// a non-bf16 execution precision all publish `None` rather than a string no anchor measured.
/// Building the contract itself must not become fallible on account of the identity.
///
/// The materialized-directory check is load-bearing rather than redundant with the tier proof:
/// `KreaRealtimeConfig::from_model_dir` keeps the shipped preset for a snapshot with no
/// `config.json`, and a directory that does not exist has none either — so without it a
/// nonexistent path would publish the `bf16` anchor coordinate.
///
/// The tier comes from the snapshot's own packed marker, never from `spec.quantize` alone: the
/// SceneWorks worker resolves a Krea Realtime tier by directory and leaves `LoadSpec::quantize` at
/// `None` for all three tiers (the tier on disk *is* the quantization), so keying on that field
/// would collapse q4, q8 and bf16 onto one string.
pub fn production_calibration_identity(spec: &LoadSpec) -> Option<MemoryCalibrationIdentity> {
    if spec.precision != mlx_gen::Precision::Bf16 {
        return None;
    }
    let root = mlx_gen::architecture_facts::materialized_root(spec)?;
    let resolved_tier = tier(spec, root).ok()?;
    production_calibration_fingerprint(MODEL_ID, resolved_tier)
        .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
}

/// Per-selector static behavior identity for the weights-free declaration surface.
///
/// The tier token comes from `spec.quantize` alone because this seam touches no filesystem: there
/// is no artifact whose packed marker could be read. `MemoryProviderContract::conformance_errors`
/// requires lowercase kebab tokens, so every component spelled in is already one.
#[cfg(test)]
fn static_behavior_identity(spec: &LoadSpec) -> MemoryCalibrationIdentity {
    let tier = match spec.quantize {
        None => "bf16",
        Some(mlx_gen::Quant::Q4) => "q4",
        Some(mlx_gen::Quant::Q8) => "q8",
        Some(_) => "unshipped",
    };
    let policy = match spec.offload_policy {
        mlx_gen::OffloadPolicy::Resident => "resident",
        mlx_gen::OffloadPolicy::Sequential => "sequential",
    };
    MemoryCalibrationIdentity::new(
        format!("{STATIC_BEHAVIOR_FINGERPRINT}-{tier}-{policy}"),
        spec.load_shape,
    )
}

/// Canonical receipt for the exact tier/direct-file/adapter load identity.
///
/// The generator cache separately retains filesystem replacement tokens. This digest is the
/// provider-facing, telemetry-safe spelling: canonical repository/revision, complete inventory,
/// content digests, validated tensor geometry, resolved tier, adapter receipt, and contract version.
pub fn canonical_artifact_identity(spec: &LoadSpec) -> Result<String> {
    canonical_artifact_identity_for_source(spec, CANONICAL_REPOSITORY, CANONICAL_REVISION)
}

fn canonical_artifact_identity_for_source(
    spec: &LoadSpec,
    repository: &str,
    revision: &str,
) -> Result<String> {
    if repository != CANONICAL_REPOSITORY || revision != CANONICAL_REVISION {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: crossed canonical repository or revision"
        )));
    }
    spec.validate_prepared_file_pins()?;
    let root = root(spec)?;
    let resolved_tier = tier(spec, root)?;
    let mut direct = required_direct_files(root, resolved_tier)?;
    direct.sort();
    let mut digest = Sha256::new();
    digest.update(ARTIFACT_RECEIPT_DOMAIN.as_bytes());
    digest.update(repository.as_bytes());
    digest.update(revision.as_bytes());
    digest.update(resolved_tier.as_bytes());
    for file in direct {
        let relative = file.strip_prefix(root).map_err(|_| {
            Error::Unsupported(format!("{MODEL_ID}: direct file escaped its tier root"))
        })?;
        let physical = inspect_file(&file)?;
        digest.update(relative.to_string_lossy().as_bytes());
        digest.update(physical.content_digest.as_bytes());
        digest.update(physical.logical_bytes.to_le_bytes());
    }
    for adapter in &spec.adapters {
        let pin = spec.file_pin_for(&adapter.path)?;
        pin.verify_unchanged()?;
        digest.update(pin.loader_path().to_string_lossy().as_bytes());
        digest.update(
            mlx_gen::gen_core::snapshot_inventory::hex_lower(&pin.content_or_identity_digest())
                .as_bytes(),
        );
        digest.update(logical_bytes(&adapter.path)?.to_le_bytes());
        digest.update(adapter.scale.to_bits().to_le_bytes());
        digest.update(
            format!(
                "{:?}:{:?}:{:?}",
                adapter.kind, adapter.pass_scales, adapter.moe_expert
            )
            .as_bytes(),
        );
    }
    Ok(format!("{:x}", digest.finalize()))
}

/// Exact resident-only contract, resolved before provider construction from the same direct files
/// the loader opens. Zero or crossed facts are errors, never a headroom-only candidate.
pub fn memory_strategy_contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::pipeline::route()
        .memory_contract_for_route(spec)
        .map_err(|error| Error::Msg(error.to_string()))
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> mlx_gen::gen_core::Result<RouteMemoryRuntimeFacts> {
    if provider_id != MODEL_ID {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "unknown Krea Realtime provider {provider_id}"
        )));
    }
    let root = root(spec)?;
    let resolved_tier = tier(spec, root)?;
    let direct = required_direct_files(root, resolved_tier)?;
    let transformer_bytes = direct
        .iter()
        .filter(|file| {
            file.file_name().is_some_and(|name| name == DIT)
                || file
                    .parent()
                    .is_some_and(|parent| parent.ends_with(TRANSFORMER))
        })
        .try_fold(0_u64, |total, file| {
            total
                .checked_add(logical_bytes(file)?)
                .ok_or_else(|| Error::Unsupported(format!("{MODEL_ID}: transformer byte overflow")))
        })?;
    let conditioning_bytes = logical_bytes(&root.join(TEXT_ENCODER))?;
    let decoder_bytes = logical_bytes(&root.join(VAE))?;
    let base_bytes = conditioning_bytes
        .checked_add(transformer_bytes)
        .and_then(|bytes| bytes.checked_add(decoder_bytes))
        .ok_or_else(|| Error::Unsupported(format!("{MODEL_ID}: resident byte sum overflow")))?;
    if base_bytes == 0 || conditioning_bytes == 0 || transformer_bytes == 0 || decoder_bytes == 0 {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: incomplete zero resident asset facts"
        )));
    }
    let overlay_bytes = spec.adapters.iter().try_fold(0_u64, |total, adapter| {
        total
            .checked_add(logical_bytes(&adapter.path)?)
            .ok_or_else(|| Error::Unsupported(format!("{MODEL_ID}: adapter byte overflow")))
    })?;
    let mut resident_components = Vec::new();
    if overlay_bytes > 0 {
        resident_components.push(MemoryResidentComponent {
            id: "adapter_stack".to_owned(),
            kind: MemoryComponentKind::AdapterStack,
            resident_bytes: overlay_bytes,
            bounded_by: None,
            residency: MemoryComponentResidency::WholeRender,
        });
    }
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: MemoryAssetFacts {
            base_bytes,
            conditioning_bytes,
            transformer_bytes,
            decoder_bytes,
            overlay_bytes,
        },
        resident_components,
        replace_resident_components: true,
        include_overlay_variable: None,
        // `calibration` names the anchor cell this load belongs to — the (provider, artifact tier)
        // coordinate a memory campaign captures against — not a completed campaign.
        calibration_override: Some(production_calibration_identity(spec)),
        streamable_override: None,
        phase_facts_override: None,
        architecture_facts_override: Some(architecture_facts(spec)),
        resolved_quant_override: None,
    })
}

/// Architecture axes for the Krea Realtime 14B route (epic SC-22657, E2).
///
/// [`KreaRealtimeConfig::krea_realtime_14b`](crate::config::KreaRealtimeConfig::krea_realtime_14b)
/// carries `WanModelConfig::wan21_t2v_14b` — Krea Realtime is Wan 2.1 T2V-14B weight for weight —
/// and `KreaRealtimeConfig::from_model_dir` overlays a snapshot's own `config.json` onto it at load.
///
/// The autoencoder is the Wan z16 **video** VAE, so `vae_temporal_scale` is a real value here: four
/// frames per latent unit over a x8 spatial scale.
///
/// When `spec` names a materialized snapshot directory this re-runs
/// `KreaRealtimeConfig::from_model_dir` — the loader's own parse — so the published trunk axes are
/// the snapshot's rather than the preset's. Krea Realtime typically ships without a `config.json`,
/// and `from_model_dir` keeps the shipped preset in that case, so a config-less snapshot publishes
/// exactly what the weights-free surface does.
fn architecture_facts(spec: &LoadSpec) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let wan = mlx_gen::architecture_facts::materialized_root(spec)
        .and_then(|root| crate::config::KreaRealtimeConfig::from_model_dir(root).ok())
        .unwrap_or_else(crate::config::KreaRealtimeConfig::krea_realtime_14b)
        .wan;
    let (_, patch_h, patch_w) = wan.patch_size;
    let (temporal_stride, spatial_stride, _) = wan.vae_stride;
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(wan.num_heads),
        // The exactness-gated helper, NOT `axis(wan.head_dim())` (SC-22667): `WanModelConfig::head_dim`
        // is a plain `dim / num_heads`, so a snapshot `config.json` whose `num_heads` does not divide
        // `dim` would publish a truncated width the loader cannot build, and `"num_heads": 0` divides
        // by zero before `axis` can decline the value. This mirrors `mlx_gen_wan`'s own derivation.
        head_dim: mlx_gen::architecture_facts::head_dim(wan.dim, wan.num_heads),
        transformer_blocks: mlx_gen::architecture_facts::axis(wan.num_layers),
        // A single scalar can only describe a square patch; an anisotropic one has no honest value.
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels: mlx_gen::architecture_facts::axis(wan.vae_z_dim),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(spatial_stride),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(temporal_stride),
        // `convert::TRANSFORMER_DTYPE` pins the reused Wan trunk to `Dtype::Bfloat16`.
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
        attention_score_budget_elements: None,
    }
}

const KREA_REALTIME_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::OverlayBytes,
];

const KREA_DECODE_TILE_EDGES: &[u32] = &[384, 320, 256, 192];
const KREA_DECODE_OVERLAPS: &[u32] = &[64];
const KREA_ATTENTION_CHUNK_SIZES: &[u32] = &[67_108_864, 16_777_216];
const KREA_TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8];
const KREA_TRANSFORMER_WINDOW_COMPONENTS: &[TransformerComponent] = &[TransformerComponent::Dit];

pub(crate) fn staged_from_memory(memory: Option<mlx_gen::gen_core::GenerationMemory>) -> bool {
    memory.is_some_and(|m| m.stage_residency || m.chunk_attention || m.stream_transformer_blocks)
}

pub(crate) fn attention_budget_from_memory(
    memory: Option<mlx_gen::gen_core::GenerationMemory>,
) -> Result<mlx_gen::attention::AttentionBudget> {
    let Some(memory) = memory else {
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    };
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: attention_chunk_size requires chunk_attention"
            )));
        }
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    }
    let size = memory
        .attention_chunk_size
        .unwrap_or(KREA_ATTENTION_CHUNK_SIZES[0]);
    if size == 0 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: attention_chunk_size must be > 0"
        )));
    }
    Ok(mlx_gen::attention::AttentionBudget::from_score_elements(
        u64::from(size),
        true,
    ))
}

pub(crate) fn transformer_window_from_memory(
    memory: Option<mlx_gen::gen_core::GenerationMemory>,
) -> Result<Option<usize>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if !memory.stream_transformer_blocks {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: transformer window parameters require stream_transformer_blocks"
            )));
        }
        return Ok(None);
    }
    if let Some(component) = memory.transformer_window_component {
        if !KREA_TRANSFORMER_WINDOW_COMPONENTS.contains(&component) {
            return Err(Error::Unsupported(format!(
                "{MODEL_ID}: unsupported transformer window component {component:?}"
            )));
        }
    }
    let window = memory
        .transformer_window_size
        .unwrap_or(KREA_TRANSFORMER_WINDOW_SIZES[0]);
    if window == 0 {
        return Err(Error::Unsupported(format!(
            "{MODEL_ID}: transformer_window_size must be > 0"
        )));
    }
    Ok(Some(window as usize))
}

pub(crate) fn explicit_decode_tiling(
    memory: Option<mlx_gen::gen_core::GenerationMemory>,
) -> Result<Option<mlx_gen::tiling::TilingConfig>> {
    mlx_gen::request_scope::explicit_decode_tiling_with_law(
        MODEL_ID,
        &mlx_gen::gen_core::SCAIL2_TILING_LAW,
        memory,
        KREA_DECODE_TILE_EDGES,
        KREA_DECODE_OVERLAPS,
        |_, _| Ok(()),
    )
}

fn static_preset_architecture_facts() -> RouteStaticArchitectureFacts {
    let wan = crate::config::KreaRealtimeConfig::krea_realtime_14b().wan;
    let (_, patch_h, patch_w) = wan.patch_size;
    let (temporal_stride, spatial_stride, _) = wan.vae_stride;
    RouteStaticArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(wan.num_heads),
        head_dim: mlx_gen::architecture_facts::head_dim(wan.dim, wan.num_heads),
        transformer_blocks: mlx_gen::architecture_facts::axis(wan.num_layers),
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels: mlx_gen::architecture_facts::axis(wan.vae_z_dim),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(spatial_stride),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(temporal_stride),
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
    }
}

pub(crate) fn krea_realtime_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
        staged_residency: RouteStagedResidencyMode::Unconditional,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: KREA_DECODE_TILE_EDGES,
            overlaps: KREA_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Chunked {
            chunk_sizes: KREA_ATTENTION_CHUNK_SIZES,
            clean_base_only: false,
            requires_staged_residency: false,
        },
        block_stack: RouteBlockStackMemorySpec::Streamable {
            window_sizes: KREA_TRANSFORMER_WINDOW_SIZES,
            components: KREA_TRANSFORMER_WINDOW_COMPONENTS,
            requires_deferred_materialization: true,
            requires_sequential_offload: RouteWindowSequentialOffload::None,
            require_streamable_weight_plan: true,
            overlay_policy: RouteWindowOverlayPolicy::DisallowRuntimeAdapters,
            withheld_reason: None,
            dense_only: false,
        },
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::PreserveLoadDefaults,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: KREA_REALTIME_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Template {
                template: "krea-realtime-14b-mlx-registry-behavior-v1-{tier}-{policy}",
                route_label: "krea-realtime-14b",
                pins: &[],
            },
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_preset_architecture_facts()),
        phase_facts: None,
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
            allow_named_components: false,
        },
        lifecycle_phases_override: Some(&[
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ]),
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

/// Weights-free declaration contract derived from [`crate::pipeline::route()`].
///
/// Production admission still uses [`memory_strategy_contract`] and its exact physical file facts.
/// This route declaration carries no asset magnitudes: it proves, for every shipped bf16/q4/q8
/// selector, that Krea Realtime exposes no optimized rung by omission, and publishes a
/// disjoint static behavior identity rather than a [`production_calibration_fingerprint`].
#[cfg(test)]
pub(crate) fn weights_free_resident_contract(spec: &LoadSpec) -> Result<MemoryProviderContract> {
    crate::pipeline::route()
        .weights_free_memory_contract(spec)
        .map_err(|error| Error::Msg(error.to_string()))
}

fn is_weights_free_contract(contract: &MemoryProviderContract) -> bool {
    contract
        .calibration
        .as_ref()
        .is_some_and(|id| id.fingerprint.starts_with(STATIC_BEHAVIOR_FINGERPRINT))
}

fn weights_free_tier(spec: &LoadSpec) -> mlx_gen::gen_core::Result<MemoryNumericTier> {
    if !matches!(
        spec.quantize,
        None | Some(mlx_gen::Quant::Q4) | Some(mlx_gen::Quant::Q8)
    ) {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: unsupported quant tier {:?}",
            spec.quantize
        )));
    }
    Ok(MemoryNumericTier {
        precision: spec.precision,
        quant: spec.quantize,
        component_precision_floors: &[],
    })
}

fn validate_weights_free_route(
    contract: &MemoryProviderContract,
    tier: MemoryNumericTier,
    context: &MemoryRunContext,
) -> mlx_gen::gen_core::Result<()> {
    if !matches!(
        context.mode.as_key(),
        "image_to_video" | "video_to_video" | "text_to_video"
    ) || context.geometry.batch != 1
        || context.use_pid
        || context.has_phases
    {
        return Err(mlx_gen::gen_core::Error::Unsupported(format!(
            "{MODEL_ID}: unsupported route context for Krea Realtime"
        )));
    }
    mlx_gen::request_scope::admit(standard_memory_strategy_safety_check(
        contract,
        context,
        Some(tier),
        None,
    ))
}

pub(crate) fn krea_component_lifetimes() -> mlx_gen::gen_core::Result<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &crate::pipeline::route().structure.residency,
    ))
}

pub(crate) fn safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if is_weights_free_contract(contract)
        && mlx_gen::architecture_facts::materialized_root(spec).is_none()
    {
        let Ok(expected) = crate::pipeline::route().weights_free_memory_contract(spec) else {
            return MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: weights-free contract no longer resolves"),
            };
        };
        if &expected != contract {
            return MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: caller contract does not match weights-free route"),
            };
        }
        return MemorySafetyDecision::from_validation(
            weights_free_tier(spec)
                .and_then(|tier| validate_weights_free_route(contract, tier, context)),
        );
    }
    checked_safety(
        spec,
        contract,
        context,
        canonical_artifact_identity(spec).is_ok(),
    )
}

/// The request-admission checks shared by [`safety_check`] and [`loaded_safety_check`].
/// `receipt_resolves` is whether [`canonical_artifact_identity`] still resolves; each caller
/// computes it exactly once.
fn checked_safety(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    receipt_resolves: bool,
) -> MemorySafetyDecision {
    let Ok(expected) = memory_strategy_contract(spec) else {
        return MemorySafetyDecision::Reject {
            reason: format!("{MODEL_ID}: resident artifact receipt no longer resolves"),
        };
    };
    let (mode, shape) = match context.mode.as_key() {
        "image_to_video" => ("image_to_video", "image"),
        "video_to_video" => ("video_to_video", "video_clip"),
        _ => {
            return MemorySafetyDecision::Reject {
                reason: format!("{MODEL_ID}: crossed resident request mode"),
            }
        }
    };
    let sealed_request_prefix =
        format!("{REQUEST_RECEIPT_DOMAIN}:{MODEL_ID}:mode={mode}:shape={shape}:");
    if &expected != contract
        || context.geometry.reference_count != 1
        || !context
            .evidence_revision
            .starts_with(&sealed_request_prefix)
        || !receipt_resolves
    {
        return MemorySafetyDecision::Reject {
            reason: format!("{MODEL_ID}: crossed resident artifact/mode/reference receipt"),
        };
    }
    default_memory_strategy_safety_check(contract, context)
}

pub(crate) fn loaded_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    loaded_artifact_identity: &str,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    let Ok(current_identity) = canonical_artifact_identity(spec) else {
        return MemorySafetyDecision::Reject {
            reason: format!("{MODEL_ID}: resident physical receipt no longer resolves"),
        };
    };
    if current_identity != loaded_artifact_identity
        || !context
            .evidence_revision
            .contains(&format!(":artifact={loaded_artifact_identity}:"))
    {
        return MemorySafetyDecision::Reject {
            reason: format!("{MODEL_ID}: crossed or mutated physical artifact receipt"),
        };
    }
    checked_safety(spec, contract, context, true)
}

/// Registry entry point for [`MemoryRegistration::contract`].
///
/// A materialized snapshot directory resolves the exact physical contract. A spec that names no
/// materialized directory is not a load at all — it is a declaration probe, the shape catalog
/// reconciliation and the SceneWorks planned-lane walk both synthesize — and it resolves the same
/// weights-free declaration contract [`crate::pipeline::route()`] derives, so a caller that reaches
/// this registration without a fixture still gets a well-formed, identity-carrying contract instead
/// of a directory-read error.
///
/// This does not widen admission. The declaration contract carries zero asset magnitudes, and the
/// paired [`safety_check`] independently re-resolves [`memory_strategy_contract`] and
/// [`canonical_artifact_identity`] against real files before any request is admitted, so a
/// nonexistent directory is still refused at the request boundary.
fn registry_contract(spec: &LoadSpec) -> mlx_gen::gen_core::Result<MemoryProviderContract> {
    if mlx_gen::architecture_facts::materialized_root(spec).is_none() {
        return crate::pipeline::route().weights_free_memory_contract(spec);
    }
    memory_strategy_contract(spec).map_err(|error| mlx_gen::gen_core::Error::Msg(error.to_string()))
}

pub const REGISTRATION: MemoryRegistration = MemoryRegistration {
    provider_id: MODEL_ID,
    contract: registry_contract,
    safety_check,
};

fn krea_valid_fixtures(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    strategy: MemoryStrategy,
) -> mlx_gen::gen_core::Result<Vec<mlx_gen::gen_core::MemoryBehaviorFixture>> {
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
        resolved_numeric_tier(spec).map_err(|err| mlx_gen::gen_core::Error::Msg(err.to_string()))?
    };
    let mut context = mlx_gen::gen_core::standard_memory_behavior_context(
        contract,
        strategy,
        tier,
        mlx_gen::gen_core::MemoryBehaviorRoute {
            mode: mlx_gen::gen_core::MemoryMode::Other("image_to_video".to_owned()),
            reference_count: 1,
            use_pid: false,
            has_phases: false,
            overlay: None,
        },
    )?;
    context.geometry.width = 832;
    context.geometry.height = 480;
    context.geometry.frames = 45;
    if contract.engages(strategy, MemoryStrategy::BoundedDecode) {
        context.selection.parameters.decode_tile_edge = KREA_DECODE_TILE_EDGES.first().copied();
        context.selection.parameters.decode_overlap = KREA_DECODE_OVERLAPS.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedAttention) {
        context.selection.parameters.attention_chunk_size =
            KREA_ATTENTION_CHUNK_SIZES.first().copied();
    }
    if contract.engages(strategy, MemoryStrategy::BoundedTransformerResidency) {
        context.selection.parameters.transformer_window_size =
            KREA_TRANSFORMER_WINDOW_SIZES.first().copied();
        context.selection.parameters.transformer_window_component =
            KREA_TRANSFORMER_WINDOW_COMPONENTS.first().copied();
    }
    contract.validate_selection(&context.selection)?;
    let mut fixture = mlx_gen::gen_core::MemoryBehaviorFixture::new(context);
    fixture.request.prompt = "weights-free Krea Realtime MLX memory behavior".to_owned();
    Ok(vec![fixture])
}

fn krea_prepare_registered_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> mlx_gen::gen_core::Result<Option<MemoryRunHandle<'static>>> {
    if is_weights_free_contract(contract)
        && mlx_gen::architecture_facts::materialized_root(spec).is_none()
    {
        let tier = weights_free_tier(spec)?;
        validate_weights_free_route(contract, tier, context)?;
    } else {
        mlx_gen::request_scope::admit(safety_check(spec, contract, context))?;
    }
    let lifetimes = krea_component_lifetimes()?;
    let plan =
        mlx_gen::request_scope::MlxExecutionPlan::from_contract(MODEL_ID, contract, context)?
            .with_default_frames(context.geometry.frames)
            .with_transformer_blocks(40)?
            .with_component_lifetimes(Some(lifetimes));
    Ok(Some(plan.into_handle_with_action(|_| {
        mlx_gen::request_scope::mlx_device_cleanup()
    })))
}

pub(crate) fn prepare_loaded_execution<'a>(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    loaded_artifact_identity: &str,
    context: &MemoryRunContext,
) -> mlx_gen::gen_core::Result<Option<MemoryRunHandle<'a>>> {
    mlx_gen::request_scope::admit(loaded_safety_check(
        spec,
        contract,
        loaded_artifact_identity,
        context,
    ))?;
    let lifetimes = krea_component_lifetimes()?;
    let plan =
        mlx_gen::request_scope::MlxExecutionPlan::from_contract(MODEL_ID, contract, context)?
            .with_default_frames(context.geometry.frames)
            .with_transformer_blocks(40)?
            .with_component_lifetimes(Some(lifetimes));
    Ok(Some(plan.into_handle_with_action(|_| {
        mlx_gen::request_scope::mlx_device_cleanup()
    })))
}

pub const MEMORY_EXECUTION: MemoryExecutionRegistration = MemoryExecutionRegistration {
    provider_id: MODEL_ID,
    valid_fixtures: krea_valid_fixtures,
    prepare_execution: krea_prepare_registered_execution,
};

/// Is an **authorized** calibration fault armed for `phase` on this request-scoped selection?
///
/// The shared request floor (`GenerationMemory::authorize_calibration_fault`) sets the pair; a
/// production selector leaves both controls unset, so this is `false` for every ordinary render.
pub(crate) fn calibration_fault_armed(
    memory: &mlx_gen::gen_core::GenerationMemory,
    phase: MemoryPhase,
) -> bool {
    memory.calibration_fault_harness_authorized && memory.calibration_error_phase == Some(phase)
}

/// Request-local conformance fault at a physical phase boundary (SC-15449, sc-22738). Mirrors the
/// FLUX/Chroma/Z-Image/Krea spelling so a lifecycle certification sees the same error at the same
/// boundaries on every MLX family.
///
/// # The boundary is the phase's EXIT, not its entry
///
/// Krea Realtime follows the FLUX/Chroma/Qwen convention: every call site raises the fault **after**
/// the phase's work has run and its produced tensor has been evaluated — the conditioning fault
/// inside `stage_components` after `encode_prompt` materializes the context and before the 14B DiT
/// and z16 VAE load (`mlx-gen-chroma/src/model.rs`, the `eval` of the embeds inside its text-phase
/// closure), the denoise fault after the AR loop with an `eval` of the latents (chroma's
/// `eval([&final_latents])` then its `Denoise` fault), the decode fault after the VAE decode has been
/// read back to host frames (`mlx-gen-flux/src/model.rs`, which force-evals its lazy decode before
/// faulting).
///
/// That is not cosmetic. The SceneWorks adapter certifies an anchor by injecting an authorized fault
/// here and then reading the engine's retained bytes against its `allows_retained` bound, so the
/// phase's real allocation has to exist when the error is returned. An entry-convention fault (the
/// anima spelling) would hand the adapter the *previous* phase's heap and certify nothing. See
/// `denoise_exit_fault` / `decode_exit_fault` in `t2v.rs` for the two render-side sites.
pub(crate) fn calibration_fault(
    memory: &mlx_gen::gen_core::GenerationMemory,
    phase: MemoryPhase,
) -> Result<()> {
    if calibration_fault_armed(memory, phase) {
        return Err(Error::Msg(format!(
            "{MODEL_ID}: injected memory-strategy calibration error at {phase:?}"
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::Quant;

    /// sc-22738: the authorized pair refuses at exactly its own phase and nowhere else.
    #[test]
    fn an_authorized_calibration_fault_refuses_at_exactly_its_named_phase() {
        for named in [
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ] {
            let mut memory = mlx_gen::gen_core::GenerationMemory::default();
            memory.authorize_calibration_fault(named);
            for phase in [
                MemoryPhase::Conditioning,
                MemoryPhase::Denoise,
                MemoryPhase::Decode,
            ] {
                assert_eq!(calibration_fault_armed(&memory, phase), phase == named);
                let result = calibration_fault(&memory, phase);
                if phase == named {
                    let error = result.expect_err("the named phase must refuse").to_string();
                    assert!(error.contains(&format!("{phase:?}")), "{error}");
                    assert!(error.contains(MODEL_ID), "{error}");
                } else {
                    assert!(result.is_ok(), "{phase:?} must not fire for {named:?}");
                }
            }
        }
    }

    /// sc-22738: a phase selection WITHOUT the harness authorization never refuses a render.
    #[test]
    fn an_unauthorized_phase_selection_never_refuses_a_render() {
        for phase in [
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ] {
            let memory = mlx_gen::gen_core::GenerationMemory {
                calibration_error_phase: Some(phase),
                calibration_fault_harness_authorized: false,
                ..Default::default()
            };
            assert!(!calibration_fault_armed(&memory, phase));
            assert!(calibration_fault(&memory, phase).is_ok(), "{phase:?}");
        }
        assert!(calibration_fault(&Default::default(), MemoryPhase::Decode).is_ok());
    }

    /// AC (SC-22662): the Krea Realtime contract publishes the axes of the Wan 2.1 T2V-14B trunk
    /// and z16 video VAE it reuses, and passes the shared facts conformance check.
    #[test]
    fn architecture_facts_follow_the_reused_wan_2_1_config() {
        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            let contract = weights_free_resident_contract(&surface.spec).unwrap();
            assert_eq!(
                contract.architecture_facts,
                mlx_gen::gen_core::MemoryArchitectureFacts {
                    attention_heads: Some(40),
                    // 5120 / 40, derived by `WanModelConfig::head_dim`.
                    head_dim: Some(128),
                    transformer_blocks: Some(40),
                    // `patch_size` is `(1, 2, 2)`: the square spatial patch is 2.
                    patch_size: Some(2),
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    // A video autoencoder: four frames per latent unit.
                    vae_temporal_scale: Some(4),
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: None,
                },
                "{} architecture facts",
                surface.selector.id()
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }
        // The published pair IS this provider's assigned VAE geometry.
        let preset_facts = architecture_facts(&weights_free_spec());
        assert_eq!(
            crate::VAE_TILING.spatial_scale as u32,
            preset_facts.vae_spatial_scale.unwrap()
        );
        assert_eq!(
            crate::VAE_TILING.temporal_scale as u32,
            preset_facts.vae_temporal_scale.unwrap()
        );
    }

    /// A spec whose weights directory is the registry's never-created contract-surface sentinel:
    /// the weights-free path, where the preset is the only geometry there is.
    fn weights_free_spec() -> LoadSpec {
        LoadSpec::new(mlx_gen::gen_core::WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ))
    }

    fn spec_for_config(dir: &Path, config: &serde_json::Value) -> LoadSpec {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        LoadSpec::new(mlx_gen::gen_core::WeightsSource::Dir(dir.to_path_buf()))
    }

    /// AC (SC-22662, review follow-up): on the **materialized** path the trunk axes come from the
    /// snapshot's own `config.json` — the file `KreaRealtimeConfig::from_model_dir` overlays at
    /// load — rather than from the compile-time preset. A snapshot mirroring the reference config
    /// agrees with the weights-free path; a fixture with mutated keys publishes the mutated axes,
    /// which is what the unconditional `architecture_facts()` this replaced would fail.
    ///
    /// The third arm pins the shipped shape: Krea Realtime ships transformer-only with no
    /// `config.json` at all, and such a snapshot must still publish the Wan 2.1 14B preset.
    #[test]
    fn materialized_trunk_axes_come_from_the_snapshot_rather_than_the_preset() {
        let preset = crate::config::KreaRealtimeConfig::krea_realtime_14b().wan;

        let mirror = tempfile::tempdir().unwrap();
        assert_eq!(
            architecture_facts(&spec_for_config(mirror.path(), &preset.to_json())),
            architecture_facts(&weights_free_spec()),
            "a snapshot mirroring the reference config must publish the preset's axes"
        );

        let mutated_dir = tempfile::tempdir().unwrap();
        let mut mutated = preset.to_json();
        mutated["num_layers"] = serde_json::json!(7);
        mutated["vae_z_dim"] = serde_json::json!(32);
        let mutated_facts = architecture_facts(&spec_for_config(mutated_dir.path(), &mutated));
        assert_eq!(
            (
                mutated_facts.transformer_blocks,
                mutated_facts.latent_channels
            ),
            (Some(7), Some(32)),
            "the materialized path must publish the snapshot's geometry, not the preset's"
        );

        let bare = tempfile::tempdir().unwrap();
        let bare_spec = LoadSpec::new(mlx_gen::gen_core::WeightsSource::Dir(
            bare.path().to_path_buf(),
        ));
        assert_eq!(
            architecture_facts(&bare_spec),
            architecture_facts(&weights_free_spec()),
            "the shipped config-less snapshot must publish the preset's axes"
        );
    }

    /// SC-22667: the head width goes through the exactness-gated shared helper, not
    /// `WanModelConfig::head_dim`'s integer division. A snapshot whose `num_heads` does not divide
    /// `dim` has no single head width — publishing the truncated quotient would declare a geometry
    /// the loader cannot build — and `"num_heads": 0` would divide by zero inside `head_dim()`
    /// before `axis` could decline it, panicking a contract build rather than declining an axis.
    ///
    /// Mutation that fails this: restoring `axis(wan.head_dim())` publishes `Some(731)` for the
    /// non-divisible fixture and panics on the zero fixture.
    #[test]
    fn a_non_uniform_head_stack_declines_the_head_width_instead_of_truncating_it() {
        let preset = crate::config::KreaRealtimeConfig::krea_realtime_14b().wan;
        assert_eq!(
            preset.dim, 5120,
            "fixture premise: the reused Wan-14B width"
        );

        let ragged_dir = tempfile::tempdir().unwrap();
        let mut ragged = preset.to_json();
        ragged["num_heads"] = serde_json::json!(7);
        let ragged_facts = architecture_facts(&spec_for_config(ragged_dir.path(), &ragged));
        assert_eq!(
            (ragged_facts.attention_heads, ragged_facts.head_dim),
            (Some(7), None),
            "5120 / 7 is not a head width any load has"
        );

        let zero_dir = tempfile::tempdir().unwrap();
        let mut zero = preset.to_json();
        zero["num_heads"] = serde_json::json!(0);
        let zero_facts = architecture_facts(&spec_for_config(zero_dir.path(), &zero));
        assert_eq!(
            (zero_facts.attention_heads, zero_facts.head_dim),
            (None, None),
            "a zero head count declines both axes rather than dividing by zero"
        );

        // The shipped geometry still publishes its exact quotient.
        let mirror = tempfile::tempdir().unwrap();
        assert_eq!(
            architecture_facts(&spec_for_config(mirror.path(), &preset.to_json())).head_dim,
            Some(128)
        );
    }

    fn tensor(path: &Path, bytes: u64, fill: u8) {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        let mut header = serde_json::to_vec(&serde_json::json!({
            "weight": {"dtype": "U8", "shape": [bytes], "data_offsets": [0, bytes]}
        }))
        .unwrap();
        let padding = (8 - header.len() % 8) % 8;
        header.extend(std::iter::repeat_n(b' ', padding));
        let mut output = Vec::with_capacity(8 + header.len() + bytes as usize);
        output.extend_from_slice(&(header.len() as u64).to_le_bytes());
        output.extend_from_slice(&header);
        output.extend(std::iter::repeat_n(fill, bytes as usize));
        std::fs::write(path, output).unwrap();
    }

    fn fixture(tier: &str, dit_bytes: u64) -> (tempfile::TempDir, LoadSpec) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().join(tier);
        std::fs::create_dir_all(&root).unwrap();
        let mut config = crate::KreaRealtimeConfig::krea_realtime_14b();
        config.wan.quantization = match tier {
            "q4" => Some(mlx_gen_wan::config::WanQuant {
                bits: 4,
                group_size: 64,
            }),
            "q8" => Some(mlx_gen_wan::config::WanQuant {
                bits: 8,
                group_size: 64,
            }),
            "bf16" => None,
            _ => unreachable!(),
        };
        std::fs::write(
            root.join(CONFIG),
            serde_json::to_vec(&config.to_json()).unwrap(),
        )
        .unwrap();
        tensor(&root.join(TEXT_ENCODER), 101, 1);
        std::fs::write(root.join(TOKENIZER), b"{}").unwrap();
        tensor(&root.join(VAE), 211, 2);
        if tier == "bf16" {
            let per_shard = dit_bytes / 7;
            for shard in 1..=7 {
                let bytes = if shard == 7 {
                    dit_bytes - per_shard * 6
                } else {
                    per_shard
                };
                tensor(
                    &root
                        .join(TRANSFORMER)
                        .join(format!("dit-{shard:05}-of-00007.safetensors")),
                    bytes,
                    shard as u8,
                );
            }
        } else {
            tensor(&root.join(DIT), dit_bytes, if tier == "q4" { 4 } else { 8 });
        }
        (temp, LoadSpec::new(WeightsSource::Dir(root)))
    }

    /// Byte-for-byte twin of the SceneWorks worker's sealed q8 fixture. This deliberately does not
    /// call the provider fixture helper: both sides must independently reproduce the same receipt.
    fn worker_sealed_fixture() -> (tempfile::TempDir, LoadSpec) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path().to_owned();
        std::fs::write(
            root.join(CONFIG),
            br#"{"quantization":{"bits":8},"denoising_step_list":[1000,937,833,625,0]}"#,
        )
        .unwrap();
        std::fs::write(root.join(TOKENIZER), b"{}").unwrap();
        tensor(&root.join(TEXT_ENCODER), 101, 101);
        tensor(&root.join(DIT), 401, 401_u64 as u8);
        tensor(&root.join(VAE), 211, 211);
        (temp, LoadSpec::new(WeightsSource::Dir(root)))
    }

    #[test]
    fn q4_q8_and_bf16_publish_nonzero_differentiated_exact_facts() {
        let (_q4_root, q4_spec) = fixture("q4", 400);
        let (_q8_root, q8_spec) = fixture("q8", 800);
        let (_bf16_root, bf16_spec) = fixture("bf16", 1_600);
        let contracts =
            [&q4_spec, &q8_spec, &bf16_spec].map(|spec| memory_strategy_contract(spec).unwrap());
        assert_eq!(contracts[0].asset_facts.transformer_bytes, 400);
        assert_eq!(contracts[1].asset_facts.transformer_bytes, 800);
        assert_eq!(contracts[2].asset_facts.transformer_bytes, 1_600);
        for contract in contracts {
            assert!(contract.asset_facts.base_bytes > 0);
            assert!(contract.asset_facts.conditioning_bytes > 0);
            assert!(contract.asset_facts.decoder_bytes > 0);
            // sc-22735: the anchor coordinate IS published now — the capture arm refuses a
            // contract without one — but it names the (provider, tier) cell, never the
            // per-byte structural receipt, which must stay out of the identity.
            let calibration = contract
                .calibration
                .as_ref()
                .expect("every shipped tier publishes its anchor cell");
            assert_eq!(calibration.load_shape, contract.load_shape);
            assert!(
                !calibration
                    .fingerprint
                    .contains(&canonical_artifact_identity(&q4_spec).unwrap()),
                "the structural artifact receipt is not the anchor coordinate"
            );
            for strategy in [
                MemoryStrategy::Resident,
                MemoryStrategy::StagedResidency,
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
            ] {
                assert!(
                    matches!(
                        contract.capability(strategy).unwrap().support,
                        MemoryStrategySupport::Implemented
                    ),
                    "{strategy:?} must be implemented on Krea Realtime"
                );
            }
            assert!(
                matches!(
                    contract
                        .capability(MemoryStrategy::BoundedTransformerResidency)
                        .unwrap()
                        .support,
                    MemoryStrategySupport::Missing
                ),
                "eager load shape withholds BoundedTransformerResidency until DeferredMaterialization"
            );
        }
        assert_ne!(
            canonical_artifact_identity(&q4_spec).unwrap(),
            canonical_artifact_identity(&q8_spec).unwrap()
        );
        assert_ne!(
            canonical_artifact_identity(&q8_spec).unwrap(),
            canonical_artifact_identity(&bf16_spec).unwrap()
        );
    }

    #[test]
    fn weights_free_witness_declares_staged_decode_attention_and_deferred_streaming() {
        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            let contract = weights_free_resident_contract(&surface.spec).unwrap();
            assert_eq!(contract.provider_id, MODEL_ID);
            assert_eq!(
                contract.asset_facts,
                mlx_gen::gen_core::MemoryAssetFacts::default()
            );
            assert!(contract.conformance_errors().is_empty());
            for strategy in [
                MemoryStrategy::Resident,
                MemoryStrategy::StagedResidency,
                MemoryStrategy::BoundedDecode,
                MemoryStrategy::BoundedAttention,
            ] {
                assert_eq!(
                    contract.capability(strategy).unwrap().support,
                    MemoryStrategySupport::Implemented,
                    "{} must implement {strategy:?}",
                    surface.selector.id()
                );
            }
            let expected_window_support = if surface.spec.load_shape
                == mlx_gen::gen_core::LoadShape::DeferredMaterialization
                && surface.spec.adapters.is_empty()
            {
                MemoryStrategySupport::Implemented
            } else {
                MemoryStrategySupport::Missing
            };
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedTransformerResidency)
                    .unwrap()
                    .support,
                expected_window_support,
                "{} BoundedTransformerResidency",
                surface.selector.id()
            );
        }
    }

    #[test]
    fn memory_strategy_and_execution_registries_conform_across_surfaces() {
        let surfaces = crate::pipeline::route()
            .derive_memory_contract_surfaces()
            .unwrap();
        assert!(!surfaces.is_empty());
        for surface in &surfaces {
            assert!(
                surface.contract.conformance_errors().is_empty(),
                "{}: {:?}",
                surface.selector.id(),
                surface.contract.conformance_errors()
            );
            for strategy in MemoryStrategy::ALL {
                let fixtures =
                    (MEMORY_EXECUTION.valid_fixtures)(&surface.spec, &surface.contract, strategy)
                        .unwrap();
                let implemented = matches!(
                    surface.contract.capability(strategy).map(|c| &c.support),
                    Some(MemoryStrategySupport::Implemented)
                );
                assert_eq!(!fixtures.is_empty(), implemented);
                for fixture in fixtures {
                    assert!(matches!(
                        (REGISTRATION.safety_check)(
                            &surface.spec,
                            &surface.contract,
                            &fixture.context,
                        ),
                        MemorySafetyDecision::Accept
                    ));
                    let mut handle = (MEMORY_EXECUTION.prepare_execution)(
                        &surface.spec,
                        &surface.contract,
                        &fixture.context,
                    )
                    .unwrap()
                    .expect("valid fixture must return an execution handle");
                    let mut req = fixture.request.clone();
                    handle.apply_to_request(&mut req).unwrap();
                    handle
                        .finish(mlx_gen::gen_core::MemoryRunOutcome::Complete)
                        .unwrap();
                }
            }
        }
    }

    /// The three production tiers, resolved from a real fixture directory the way the contract
    /// builder resolves them. Keyed on the tier set, never a frozen count.
    fn production_identities() -> std::collections::BTreeMap<&'static str, String> {
        ["q4", "q8", "bf16"]
            .into_iter()
            .map(|tier| {
                let (root, spec) = fixture(tier, 400);
                let fingerprint = memory_strategy_contract(&spec)
                    .unwrap()
                    .calibration
                    .expect("a shipped tier publishes its anchor cell")
                    .fingerprint;
                drop(root);
                (tier, fingerprint)
            })
            .collect()
    }

    /// AC (sc-22735 a): each shipped tier publishes its own anchor coordinate in the documented
    /// `krea-realtime-14b-<tier>-mlx-resident-ladder-v1` format, and the three are pairwise
    /// distinct — the defect this replaces is `LoadSpec::quantize` being `None` for all three
    /// tiers, which would have collapsed them onto one string.
    #[test]
    fn every_shipped_tier_publishes_its_own_production_anchor_identity() {
        let identities = production_identities();
        for (tier, fingerprint) in &identities {
            assert_eq!(
                *fingerprint,
                format!("krea-realtime-14b-{tier}-mlx-resident-ladder-v1"),
                "{tier} anchor coordinate"
            );
            assert_eq!(
                production_calibration_fingerprint(MODEL_ID, tier).as_ref(),
                Some(fingerprint)
            );
            assert!(mlx_gen::gen_core::validate_calibration_fingerprint(fingerprint).is_ok());
        }
        let distinct: std::collections::BTreeSet<&String> = identities.values().collect();
        assert_eq!(
            distinct.len(),
            identities.len(),
            "the tiers must not collapse onto one anchor string: {identities:?}"
        );
        // A foreign provider id has no cell in this table.
        assert_eq!(
            production_calibration_fingerprint("wan_2_1_14b", "q4"),
            None
        );
    }

    /// AC (sc-22735 b): the weights-free declaration surface publishes an identity that is
    /// `Some`, carries the spec's own load shape (the SceneWorks planned-lane gate asserts that
    /// equality), and can never be confused with a production anchor string.
    #[test]
    fn the_weights_free_surface_publishes_a_distinct_static_behavior_identity() {
        let production: std::collections::BTreeSet<String> =
            production_identities().into_values().collect();
        let mut seen = 0_usize;
        for surface in mlx_gen::gen_core::mlx_memory_contract_surface_specs() {
            let contract = weights_free_resident_contract(&surface.spec).unwrap();
            let calibration = contract
                .calibration
                .as_ref()
                .unwrap_or_else(|| panic!("{} publishes no identity", surface.selector.id()));
            assert_eq!(
                calibration.load_shape,
                surface.spec.load_shape,
                "{} static identity must carry its own load shape",
                surface.selector.id()
            );
            assert!(
                calibration
                    .fingerprint
                    .starts_with(STATIC_BEHAVIOR_FINGERPRINT),
                "{} published {}",
                surface.selector.id(),
                calibration.fingerprint
            );
            assert!(
                !production.contains(&calibration.fingerprint),
                "{} published a production anchor string {}",
                surface.selector.id(),
                calibration.fingerprint
            );
            assert!(contract.conformance_errors().is_empty());
            seen += 1;
        }
        assert!(seen > 0, "the surface walk must not be vacuous");

        // The tier and policy tokens are the two axes this weights-free seam can actually see.
        let mut spec = weights_free_spec();
        assert_eq!(
            static_behavior_identity(&spec).fingerprint,
            format!("{STATIC_BEHAVIOR_FINGERPRINT}-bf16-resident")
        );
        spec.quantize = Some(Quant::Q8);
        spec.offload_policy = mlx_gen::OffloadPolicy::Sequential;
        assert_eq!(
            static_behavior_identity(&spec).fingerprint,
            format!("{STATIC_BEHAVIOR_FINGERPRINT}-q8-sequential")
        );
    }

    /// AC (sc-22735 c): an unprovable tier publishes no identity and never turns a contract build
    /// into an error it was not before.
    #[test]
    fn an_unprovable_tier_fails_closed_to_no_identity() {
        // No directory at all, and a file-backed source: neither can prove an artifact tier.
        assert!(production_calibration_identity(&weights_free_spec()).is_none());
        assert!(
            production_calibration_identity(&LoadSpec::new(WeightsSource::File(
                "/nonexistent-krea-realtime/dit.safetensors".into()
            )))
            .is_none()
        );

        // A real q4 snapshot loaded at an execution precision no anchor was captured at: the
        // contract still builds, with its exact physical facts, and simply declines the cell.
        let (_root, mut spec) = fixture("q4", 400);
        assert!(production_calibration_identity(&spec).is_some());
        spec.precision = mlx_gen::Precision::Fp32;
        let contract = memory_strategy_contract(&spec).expect("the contract must still build");
        assert!(contract.calibration.is_none());
        assert!(contract.asset_facts.base_bytes > 0);
    }

    /// AC (sc-22735, second half): the SceneWorks planned-lane gate
    /// (`every_planned_mlx_lane_resolves_a_weights_free_provider_contract`) synthesizes a
    /// weights-free `LoadSpec` over a directory that does not exist and, finding no memory-contract
    /// fixture for this provider, falls back to `MemoryRegistration::contract`. That fallback must
    /// build, name this provider, and carry an identity whose load shape is the spec's.
    #[test]
    fn the_registry_registration_resolves_a_weights_free_contract_for_every_planned_lane() {
        for load_shape in [
            mlx_gen::gen_core::LoadShape::EagerMaterialization,
            mlx_gen::gen_core::LoadShape::DeferredMaterialization,
        ] {
            for quantize in [None, Some(Quant::Q4), Some(Quant::Q8)] {
                let mut spec = LoadSpec::new(WeightsSource::Dir("fixture".into()));
                spec.load_shape = load_shape;
                spec.quantize = quantize;
                let contract = (REGISTRATION.contract)(&spec).unwrap_or_else(|error| {
                    panic!("planned lane {quantize:?}/{load_shape:?} cannot build: {error}")
                });
                assert_eq!(contract.provider_id, MODEL_ID);
                assert_eq!(contract.load_shape, load_shape);
                let calibration = contract
                    .calibration
                    .as_ref()
                    .expect("a planned lane must resolve a calibratable contract");
                assert_eq!(calibration.load_shape, load_shape);
            }
        }

        // A materialized snapshot still resolves the exact physical contract, not the witness.
        let (_root, spec) = fixture("q8", 800);
        let contract = (REGISTRATION.contract)(&spec).unwrap();
        assert!(contract.asset_facts.base_bytes > 0);
        assert_eq!(
            contract.calibration.unwrap().fingerprint,
            "krea-realtime-14b-q8-mlx-resident-ladder-v1"
        );
    }

    #[test]
    fn crossed_packed_tier_and_empty_direct_file_fail_before_load() {
        let (_root, mut spec) = fixture("q4", 400);
        spec.quantize = Some(Quant::Q8);
        assert!(memory_strategy_contract(&spec)
            .unwrap_err()
            .to_string()
            .contains("crossed packed tier"));

        let (_root, spec) = fixture("q8", 800);
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!()
        };
        std::fs::write(root.join(VAE), []).unwrap();
        assert!(memory_strategy_contract(&spec)
            .unwrap_err()
            .to_string()
            .contains("safetensors"));
    }

    #[test]
    fn physical_receipt_rejects_same_length_mutation_crossed_source_and_inventory_drift() {
        let (_root, spec) = fixture("q4", 400);
        let identity = canonical_artifact_identity(&spec).unwrap();
        let WeightsSource::Dir(root) = &spec.weights else {
            unreachable!()
        };
        let path = root.join(DIT);
        let mut bytes = std::fs::read(&path).unwrap();
        let last = bytes.len() - 1;
        bytes[last] ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert_ne!(identity, canonical_artifact_identity(&spec).unwrap());
        assert!(canonical_artifact_identity_for_source(
            &spec,
            "other/repository",
            CANONICAL_REVISION
        )
        .is_err());
        assert!(canonical_artifact_identity_for_source(
            &spec,
            CANONICAL_REPOSITORY,
            "other-revision"
        )
        .is_err());
        std::fs::write(root.join("extra.json"), b"{}").unwrap();
        assert!(canonical_artifact_identity(&spec).is_err());
        std::fs::remove_file(root.join("extra.json")).unwrap();
        std::fs::remove_file(root.join(VAE)).unwrap();
        assert!(canonical_artifact_identity(&spec).is_err());
    }

    fn resident_context(
        mode: &str,
        shape: &str,
        artifact: &str,
        quant: Option<Quant>,
    ) -> MemoryRunContext {
        MemoryRunContext {
            low_res_start: None,

            reference_resources: None,
            selection: mlx_gen::gen_core::MemorySelection {
                strategy: MemoryStrategy::Resident,
                parameters: Default::default(),
                tier: mlx_gen::gen_core::MemoryNumericTier {
                    precision: mlx_gen::Precision::Bf16,
                    quant,
                    component_precision_floors: &[],
                },
            },
            optimization_authority: mlx_gen::gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: mlx_gen::gen_core::MEMORY_CALIBRATION_ABI,
            // sc-22735: the contract now publishes an anchor coordinate, so an admitting caller
            // must carry the matching one through the calibration handshake. These fixtures pack
            // the tier they request, so the requested `quant` names the artifact tier here.
            calibration_fingerprint: production_calibration_fingerprint(
                MODEL_ID,
                match quant {
                    None => "bf16",
                    Some(Quant::Q4) => "q4",
                    Some(Quant::Q8) => "q8",
                    Some(other) => panic!("fixture premise: unshipped tier {other:?}"),
                },
            )
            .expect("every shipped tier has an anchor coordinate"),
            load_shape: mlx_gen::gen_core::LoadShape::EagerMaterialization,
            mode: mlx_gen::gen_core::MemoryMode::Other(mode.to_owned()),
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: mlx_gen::gen_core::MemoryGeometry {
                width: 832,
                height: 480,
                batch: 1,
                frames: 45,
                reference_count: 1,
            },
            overlay: None,
            budget: mlx_gen::gen_core::MemoryBudget {
                total_bytes: 1 << 30,
                committed_bytes: 0,
                reclaimable_bytes: 0,
                reserved_headroom_bytes: 0,
            },
            predicted_peak_bytes: 713,
            cache_state: mlx_gen::gen_core::MemoryCacheState::Cold,
            evidence_revision: format!(
                "provider-resident-video-request-v3:{MODEL_ID}:mode={mode}:shape={shape}:sourceFrames=45:strength=3eb33333:nativeCadence=true:artifact={artifact}:adapter=none:digest"
            ),
        }
    }

    #[test]
    fn safety_accepts_exact_i2v_and_v2v_receipts_and_rejects_crossed_mode_shape() {
        for (tier, bytes, quant) in [
            ("q4", 400, Some(Quant::Q4)),
            ("q8", 800, Some(Quant::Q8)),
            ("bf16", 1_600, None),
        ] {
            let (_root, spec) = fixture(tier, bytes);
            let contract = memory_strategy_contract(&spec).unwrap();
            let artifact = canonical_artifact_identity(&spec).unwrap();
            for (mode, shape) in [
                ("image_to_video", "image"),
                ("video_to_video", "video_clip"),
            ] {
                let context = resident_context(mode, shape, &artifact, quant);
                assert!(matches!(
                    safety_check(&spec, &contract, &context),
                    MemorySafetyDecision::Accept
                ));
                assert!(matches!(
                    loaded_safety_check(&spec, &contract, &artifact, &context),
                    MemorySafetyDecision::Accept
                ));
            }
        }
        let (_root, spec) = fixture("q4", 400);
        let contract = memory_strategy_contract(&spec).unwrap();
        let artifact = canonical_artifact_identity(&spec).unwrap();
        let crossed = resident_context("video_to_video", "image", &artifact, Some(Quant::Q4));
        assert!(matches!(
            safety_check(&spec, &contract, &crossed),
            MemorySafetyDecision::Reject { .. }
        ));
        let mut crossed =
            resident_context("video_to_video", "video_clip", &artifact, Some(Quant::Q4));
        crossed.geometry.reference_count = 2;
        assert!(matches!(
            safety_check(&spec, &contract, &crossed),
            MemorySafetyDecision::Reject { .. }
        ));

        // sc-22735: a caller admitting against another cell's anchor coordinate — or against no
        // coordinate at all, the pre-story shape — is refused by the calibration handshake.
        for fingerprint in [
            production_calibration_fingerprint(MODEL_ID, "q8").unwrap(),
            String::new(),
        ] {
            let mut crossed =
                resident_context("video_to_video", "video_clip", &artifact, Some(Quant::Q4));
            crossed.calibration_fingerprint = fingerprint;
            assert!(matches!(
                safety_check(&spec, &contract, &crossed),
                MemorySafetyDecision::Reject { .. }
            ));
        }
    }

    #[test]
    fn worker_sealed_v3_artifact_receipt_is_provider_accepted() {
        const WORKER_SEALED_ARTIFACT: &str =
            "59024c46ca617e4a45071e685bbefcea282cad6e2e41c0ab909a78e1dff77e7c";
        let (_root, spec) = worker_sealed_fixture();
        let contract = memory_strategy_contract(&spec).unwrap();
        let artifact = canonical_artifact_identity(&spec).unwrap();
        assert_eq!(artifact, WORKER_SEALED_ARTIFACT);
        let context = resident_context(
            "video_to_video",
            "video_clip",
            WORKER_SEALED_ARTIFACT,
            Some(Quant::Q8),
        );
        assert!(matches!(
            safety_check(&spec, &contract, &context),
            MemorySafetyDecision::Accept
        ));
        assert!(matches!(
            loaded_safety_check(&spec, &contract, WORKER_SEALED_ARTIFACT, &context),
            MemorySafetyDecision::Accept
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
        for (provider, tier, expected) in [
            (
                MODEL_ID,
                "bf16",
                Some("krea-realtime-14b-bf16-mlx-resident-ladder-v1"),
            ),
            (
                MODEL_ID,
                "q4",
                Some("krea-realtime-14b-q4-mlx-resident-ladder-v1"),
            ),
            (
                MODEL_ID,
                "q8",
                Some("krea-realtime-14b-q8-mlx-resident-ladder-v1"),
            ),
            (MODEL_ID, "nvfp4", None),
            ("krea_unknown", "q4", None),
        ] {
            assert_eq!(
                production_calibration_fingerprint(provider, tier).as_deref(),
                expected
            );
        }
    }
}
