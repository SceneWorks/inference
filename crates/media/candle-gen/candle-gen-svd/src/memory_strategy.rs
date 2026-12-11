//! Exact, estimate-backed Resident authority for SceneWorks' public Candle SVD-XT route.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use candle_gen::gen_core::{
    self, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts, MemoryBehaviorFixture,
    MemoryBudget, MemoryCacheState, MemoryContractSurfaceSelector, MemoryContractSurfaceTier,
    MemoryFormulaVariable, MemoryGeometry, MemoryMode, MemoryNumericTier,
    MemoryOptimizationAuthority, MemoryProviderContract, MemoryRunContext, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, OffloadPolicy, Precision, ResidentRequestMemory,
    RouteAttentionMemorySpec, RouteBlockStackMemorySpec, RouteCalibrationSpec,
    RouteCodecMemorySpec, RouteControlOverlayRule, RouteCudaCapabilityMode,
    RouteCudaWindowMaterialization, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteSynchronizedPhaseRelease, WeightsSource,
};
use sha2::{Digest, Sha256};

pub const CANONICAL_REPOSITORY: &str = "stabilityai/stable-video-diffusion-img2vid-xt";
pub const PUBLIC_GEOMETRIES: &[(u32, u32)] = &[(1024, 576), (576, 1024)];
pub const PUBLIC_FPS: &[u32] = &[6, 7, 8, 10, 12, 25];
pub const NATIVE_SCHEDULE: &str = "svd-edm-karras-v-prediction";
pub use crate::vae::{DECODE_OVERLAP, DECODE_TILE_EDGES};
const SVD_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const RECEIPT_VERSION: &str = "svd-candle-resident-v1";
const EXPECTED_TENSOR_INVENTORY: &[&str] = &[
    "image_encoder/model.fp16.safetensors",
    "image_encoder/model.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
];
const SELECTED_FILES: &[(&str, Component)] = &[
    ("image_encoder/model.safetensors", Component::Conditioning),
    (
        "unet/diffusion_pytorch_model.safetensors",
        Component::Transformer,
    ),
    (
        "vae/diffusion_pytorch_model.safetensors",
        Component::Decoder,
    ),
];

#[derive(Clone, Copy)]
enum Component {
    Conditioning,
    Transformer,
    Decoder,
}

#[derive(Clone, Debug)]
struct SealedFile {
    relative: &'static str,
    pin: gen_core::PinnedWeightsFile,
    digest: String,
    resident_bytes: u64,
}

#[derive(Clone, Debug)]
pub struct PreparedSvdMemory {
    pub contract: MemoryProviderContract,
    pub artifact_identity: String,
    pub revision: String,
    tier: MemoryNumericTier,
    root: PathBuf,
    files: Vec<SealedFile>,
    /// Whether the full content digest of every sealed file has already been verified for this
    /// loaded artifact. `components()` re-runs `ensure_unchanged` on every generate, and a full
    /// re-hash of the multi-GB snapshot per request is not what that guard is for: the per-file
    /// stat pin (size + mtime + ctime + inode + symlink target) is the cheap identity check, and it
    /// is re-run every time. The expensive byte-for-byte digest runs once, at admission.
    digest_verified: Arc<AtomicBool>,
}

fn sha256_file(path: &Path) -> gen_core::Result<String> {
    Ok(gen_core::snapshot_inventory::hex_lower(
        &gen_core::snapshot_inventory::sha256_file(path)?,
    ))
}

fn tensor_inventory(root: &Path) -> gen_core::Result<Vec<String>> {
    let mut inventory = Vec::new();
    for sub in ["image_encoder", "unet", "vae"] {
        let dir = root.join(sub);
        if !dir.is_dir() {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: snapshot is missing {sub}/",
                crate::MODEL_ID
            )));
        }
        for entry in std::fs::read_dir(&dir)? {
            let path = entry?.path();
            if path.extension().and_then(|value| value.to_str()) == Some("safetensors") {
                inventory.push(format!(
                    "{sub}/{}",
                    path.file_name()
                        .and_then(|value| value.to_str())
                        .ok_or_else(|| gen_core::Error::Unsupported(format!(
                            "{}: non-UTF8 tensor inventory",
                            crate::MODEL_ID
                        )))?
                ));
            }
        }
    }
    inventory.sort();
    Ok(inventory)
}

fn repository_revision(root: &Path) -> gen_core::Result<String> {
    const REPO_DIR: &str = "models--stabilityai--stable-video-diffusion-img2vid-xt";
    let canonical = std::fs::canonicalize(root)?;
    let components = canonical
        .components()
        .map(|component| component.as_os_str().to_string_lossy().into_owned())
        .collect::<Vec<_>>();
    if let Some(repo) = components.iter().position(|part| part == REPO_DIR) {
        if components.get(repo + 1).map(String::as_str) == Some("snapshots")
            && repo + 3 == components.len()
        {
            let revision = components.get(repo + 2).cloned().unwrap_or_default();
            if revision.len() == 40
                && revision
                    .bytes()
                    .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
            {
                return Ok(revision);
            }
        }
    }

    let mut identity = Sha256::new();
    identity.update(b"svd-local-snapshot-path-v1");
    identity.update(canonical.as_os_str().as_encoded_bytes());
    Ok(format!("local:{:x}", identity.finalize()))
}

fn validate_load_spec(spec: &LoadSpec) -> gen_core::Result<&Path> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: exact SVD memory authority requires directory weights",
            crate::MODEL_ID
        )));
    };
    if candle_gen::gen_core::env_flag("SVD_FORCE_F16")
        || candle_gen::gen_core::env_flag("SVD_FORCE_BF16")
        || spec.precision != Precision::Bf16
        || spec.quantize.is_some()
        || !spec.adapters.is_empty()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !matches!(
            spec.offload_policy,
            gen_core::OffloadPolicy::Resident | gen_core::OffloadPolicy::Sequential
        )
        || spec.resolved_route.as_deref() != Some(crate::MODEL_ID)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: load is outside the unquantized SVD-XT surface",
            crate::MODEL_ID
        )));
    }
    gen_core::reject_unknown_components(spec, &[], crate::MODEL_ID)?;
    Ok(root)
}

pub fn prepare_load_spec(spec: &mut LoadSpec) -> gen_core::Result<()> {
    let root = validate_load_spec(spec)?.to_path_buf();
    let actual = tensor_inventory(&root)?;
    let expected = EXPECTED_TENSOR_INVENTORY
        .iter()
        .map(|value| (*value).to_owned())
        .collect::<Vec<_>>();
    if actual != expected {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: incomplete or extra SVD tensor inventory (expected {expected:?}, got {actual:?})",
            crate::MODEL_ID
        )));
    }
    let pins = EXPECTED_TENSOR_INVENTORY
        .iter()
        .map(|relative| gen_core::PinnedWeightsFile::pin(root.join(relative)))
        .collect::<gen_core::Result<Vec<_>>>()?;
    spec.prepare_with_file_pins(pins)
}

fn component_bytes(path: &Path) -> gen_core::Result<u64> {
    // CLIP's position embeddings are indexed. Rank-two UNet and VAE projections use Linear.
    candle_gen::logical_weights::component_f32_bytes(path, true, |name, shape| {
        shape.len() == 2 && name.ends_with(".weight") && !name.ends_with("embedding.weight")
    })
}

struct CapturedSvdArtifacts<'a> {
    root: &'a Path,
    revision: String,
    facts: MemoryAssetFacts,
    files: Vec<SealedFile>,
    artifact_identity: String,
    tier: MemoryNumericTier,
}

impl PreparedSvdMemory {
    fn capture_artifacts(spec: &LoadSpec) -> gen_core::Result<CapturedSvdArtifacts<'_>> {
        let root = validate_load_spec(spec)?;
        spec.validate_prepared_file_pins()?;
        let revision = repository_revision(root)?;
        let actual = tensor_inventory(root)?;
        let expected = EXPECTED_TENSOR_INVENTORY
            .iter()
            .map(|value| (*value).to_owned())
            .collect::<Vec<_>>();
        if actual != expected {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: incomplete or extra SVD tensor inventory",
                crate::MODEL_ID
            )));
        }

        let mut facts = MemoryAssetFacts::default();
        let mut files = Vec::new();
        let mut identity = Sha256::new();
        identity.update(RECEIPT_VERSION.as_bytes());
        identity.update(CANONICAL_REPOSITORY.as_bytes());
        identity.update(revision.as_bytes());
        for &(relative, component) in SELECTED_FILES {
            let path = root.join(relative);
            let absolute = std::path::absolute(&path)?;
            let pin = spec
                .prepared_file_pins()
                .get(&absolute)
                .cloned()
                .ok_or_else(|| {
                    gen_core::Error::Unsupported(format!(
                        "{}: prepared receipt is missing {relative}",
                        crate::MODEL_ID
                    ))
                })?;
            pin.ensure_unchanged()?;
            let resident_bytes = component_bytes(&path)?;
            if resident_bytes == 0 {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: {relative} has zero resident bytes",
                    crate::MODEL_ID
                )));
            }
            let digest = sha256_file(&path)?;
            identity.update(relative.as_bytes());
            identity.update(digest.as_bytes());
            identity.update(resident_bytes.to_le_bytes());
            match component {
                Component::Conditioning => facts.conditioning_bytes = resident_bytes,
                Component::Transformer => facts.transformer_bytes = resident_bytes,
                Component::Decoder => facts.decoder_bytes = resident_bytes,
            }
            files.push(SealedFile {
                relative,
                pin,
                digest,
                resident_bytes,
            });
        }
        facts.base_bytes = facts
            .conditioning_bytes
            .checked_add(facts.transformer_bytes)
            .and_then(|bytes| bytes.checked_add(facts.decoder_bytes))
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{}: base byte overflow", crate::MODEL_ID))
            })?;
        let artifact_identity = format!("{:x}", identity.finalize());
        let tier = MemoryNumericTier {
            // The LoadSpec uses Bf16 as the dense product sentinel, but Candle SVD deliberately
            // materializes the image encoder, UNet, and VAE as F32.
            precision: Precision::Fp32,
            quant: None,
            component_precision_floors: &[],
        };
        Ok(CapturedSvdArtifacts {
            root,
            revision,
            facts,
            files,
            artifact_identity,
            tier,
        })
    }

    pub fn prepare(spec: &LoadSpec) -> gen_core::Result<Self> {
        let CapturedSvdArtifacts {
            root,
            revision,
            facts,
            files,
            artifact_identity,
            tier,
        } = Self::capture_artifacts(spec)?;
        let contract = crate::route().derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            RouteMemoryRuntimeFacts {
                asset_facts: facts,
                architecture_facts_override: Some(architecture_facts_from_snapshot(
                    crate::MODEL_ID,
                    root,
                    spec,
                )),
                ..Default::default()
            },
        )?;
        let prepared = Self {
            contract,
            artifact_identity,
            revision,
            tier,
            root: root.to_path_buf(),
            files,
            digest_verified: Arc::new(AtomicBool::new(false)),
        };
        prepared.ensure_unchanged()?;
        Ok(prepared)
    }

    pub fn ensure_unchanged(&self) -> gen_core::Result<()> {
        if candle_gen::gen_core::env_flag("SVD_FORCE_F16")
            || candle_gen::gen_core::env_flag("SVD_FORCE_BF16")
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: Candle dtype override appeared after admission",
                crate::MODEL_ID
            )));
        }
        if tensor_inventory(&self.root)?
            != EXPECTED_TENSOR_INVENTORY
                .iter()
                .map(|value| (*value).to_owned())
                .collect::<Vec<_>>()
        {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: SVD tensor inventory changed after admission",
                crate::MODEL_ID
            )));
        }
        // Verify content digests only until the artifact has been proven once; the stat pin below
        // is re-checked on every call and is what detects a swapped or rewritten file thereafter.
        let verify_digests = !self.digest_verified.load(Ordering::Acquire);
        for file in &self.files {
            file.pin.ensure_unchanged()?;
            let path = self.root.join(file.relative);
            if verify_digests && sha256_file(&path)? != file.digest {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: {} changed after admission",
                    crate::MODEL_ID,
                    file.relative
                )));
            }
            let resident = component_bytes(&path)?;
            if resident != file.resident_bytes {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: {} tensor geometry changed after admission",
                    crate::MODEL_ID,
                    file.relative
                )));
            }
        }
        if verify_digests {
            self.digest_verified.store(true, Ordering::Release);
        }
        Ok(())
    }

    pub fn numeric_tier(&self) -> MemoryNumericTier {
        self.tier
    }
}

/// Snapshot-gated architecture facts for the SVD-XT route (epic SC-22657, E2).
///
/// SVD's denoiser is a **UNet**, not a transformer stack, and this crate's loader does not parse
/// `unet/config.json`: it builds [`crate::config::UnetConfig`] and [`crate::config::VaeConfig`] from
/// their `Default` impls (a transcription of the published `stabilityai/...-img2vid-xt` JSON), so
/// those are the structures read here. Three of the eight axes are structurally absent as a result,
/// and each is declared absent rather than guessed:
///
/// * `attention_heads` — the UNet's head count is **per stage** (`[5, 10, 20, 20]`). There is no
///   single uniform head count to publish, and naming any one of them would describe one block.
/// * `transformer_blocks` — a UNet is not a uniform stack of transformer blocks; it is a
///   down/mid/up ladder of res-blocks with attention interleaved.
/// * `patch_size` — the UNet consumes the latent directly; there is no patchification stage.
///
/// `head_dim` survives because it is uniform even though the head *count* is not: every stage's
/// `block_out_channels[i] / num_attention_heads[i]` is 64. The quotient is computed across all
/// stages and published only if they agree, so a config that broke that property would decline the
/// axis rather than pick a stage.
///
/// `vae_temporal_scale` is `Some(1)`, and that is a real value rather than a placeholder: SVD ships
/// `AutoencoderKLTemporalDecoder`, a 2-D encoder with a temporal decoder, so pixel frames map 1:1
/// onto latent frames (`SvdVae::VAE_TILING { temporal_scale: 1 }`).
///
/// `activation_dtype_width` comes from [`crate::dense_dtype`] — the same function the loader calls
/// to pick the dtype it materializes — so the declared width tracks the `SVD_FORCE_F16` /
/// `SVD_FORCE_BF16` escapes instead of restating the f32 default.
///
/// A weights-free contract — no materialized snapshot directory — publishes
/// `MemoryArchitectureFacts::default()`.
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
    _root: &std::path::Path,
    _spec: &LoadSpec,
) -> gen_core::MemoryArchitectureFacts {
    use candle_gen::architecture_facts as af;

    let unet = crate::config::UnetConfig::default();
    let vae = crate::config::VaeConfig::default();
    let mut per_stage = unet
        .block_out_channels
        .iter()
        .zip(&unet.num_attention_heads)
        .map(|(channels, heads)| af::head_dim(af::declared(*channels), af::declared(*heads)));
    // Uniform across every stage or nothing: `first` seeds the comparison so an empty ladder is
    // `None` rather than a vacuous agreement.
    let head_dim = match per_stage.next() {
        Some(first) if first.is_some() && per_stage.all(|stage| stage == first) => first,
        _ => None,
    };
    gen_core::MemoryArchitectureFacts {
        // Structurally absent: the UNet's head count differs per stage (5/10/20/20).
        attention_heads: None,
        head_dim,
        // Structurally absent: a UNet is not a uniform stack of transformer blocks.
        transformer_blocks: None,
        // Structurally absent: the UNet consumes the latent directly; there is no patchification.
        patch_size: None,
        latent_channels: af::declared(vae.latent_channels),
        vae_spatial_scale: u32::try_from(crate::vae::SvdVae::VAE_TILING.spatial_scale)
            .ok()
            .filter(|scale| *scale != 0),
        // 1 is a real value here: the temporal decoder emits one frame per latent frame.
        vae_temporal_scale: u32::try_from(crate::vae::SvdVae::VAE_TILING.temporal_scale)
            .ok()
            .filter(|scale| *scale != 0),
        activation_dtype_width: af::dtype_width(crate::dense_dtype()),
        attention_score_budget_elements: None,
    }
}

const SVD_SURFACE_SELECTORS: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Resident,
        load_shape: LoadShape::DeferredMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: OffloadPolicy::Sequential,
        load_shape: LoadShape::DeferredMaterialization,
    },
];

const SVD_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
];

/// Route-level S+D memory specification attached to `svd_xt`.
pub(crate) fn memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(SVD_SURFACE_SELECTORS),
        backend: RouteMemoryBackendSpec::CandleCuda {
            device_residency: true,
            host_backed_weights: RouteCudaCapabilityMode::Always,
            host_to_device_block_materialization: RouteCudaCapabilityMode::Disabled,
            window_conformance: RouteCudaWindowMaterialization::DeviceFormatTransfer,
        },
        staged_residency: RouteStagedResidencyMode::FromResidencySurface,
        synchronized_phase_release: RouteSynchronizedPhaseRelease::Always,
        codec: RouteCodecMemorySpec::TilingSupported {
            tile_edges: DECODE_TILE_EDGES,
            overlaps: SVD_DECODE_OVERLAPS,
            clean_base_only: false,
            requires_staged_residency: false,
            decode_geometry_policy_authoritative: false,
            decode_geometry_policy_family: None,
            absent_when_component: None,
        },
        pid_decode: None,
        attention: RouteAttentionMemorySpec::Missing,
        block_stack: RouteBlockStackMemorySpec::Unsupported,
        additional_prerequisites: &[],
        resident_request_memory: ResidentRequestMemory::ExplicitResident,
        formula: RouteMemoryFormulaSpec {
            mode: RouteFormulaEnvelopeMode::PhaseWhenEmptyComponentWhenNonEmpty,
            base_variables: SVD_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: false,
            include_transformer_window_when_implemented: false,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec::default(),
        architecture: RouteMemoryArchitectureSpec::SnapshotGated,
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: false,
            require_dir_in_production: false,
            required_precision: Some(Precision::Bf16),
            validate_supported_quants_from_weight_plan: true,
            allow_adapters: false,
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

pub(crate) fn validate_load(_provider_id: &str, spec: &LoadSpec) -> gen_core::Result<()> {
    validate_load_spec(spec).map(|_| ())
}

pub(crate) fn runtime_facts(
    _provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    let captured = PreparedSvdMemory::capture_artifacts(spec)?;
    Ok(RouteMemoryRuntimeFacts {
        asset_facts: captured.facts,
        architecture_facts_override: Some(architecture_facts_from_snapshot(
            crate::MODEL_ID,
            captured.root,
            spec,
        )),
        ..Default::default()
    })
}

pub fn memory_strategy_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    PreparedSvdMemory::prepare(spec).map(|prepared| prepared.contract)
}

fn one_reference(request: &GenerationRequest) -> gen_core::Result<&gen_core::Image> {
    if request.conditioning.len() != 1 {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: public SVD memory route requires exactly one conditioning carrier",
            crate::MODEL_ID
        )));
    }
    match &request.conditioning[0] {
        gen_core::Conditioning::Reference {
            image,
            strength: None,
        } => Ok(image),
        _ => Err(gen_core::Error::Unsupported(format!(
            "{}: public SVD memory route requires one strength-free Reference",
            crate::MODEL_ID
        ))),
    }
}

pub fn validate_memory_request(request: &GenerationRequest) -> gen_core::Result<()> {
    let reference = one_reference(request)?;
    let expected_pixels = gen_core::imageops::checked_image_buffer_len(
        reference.width as usize,
        reference.height as usize,
        3,
    );
    let unsupported_sampler = request
        .sampler
        .as_deref()
        .is_some_and(|sampler| !candle_gen::curated_sampler_names().contains(&sampler));
    let frames = request.frames.unwrap_or_default();
    let steps = request.steps.unwrap_or_default();
    let svd = request.extensions.svd.as_ref();
    let conditioning_fps = svd.and_then(|s| s.conditioning_fps).unwrap_or_default();
    let motion = svd.and_then(|s| s.motion_bucket_id).unwrap_or(f32::NAN);
    let noise = svd.and_then(|s| s.noise_aug_strength).unwrap_or(f32::NAN);
    let chunk = svd.and_then(|s| s.decode_chunk_size).unwrap_or_default();
    if !matches!(request.video_mode.as_deref(), None | Some("image_to_video"))
        || !request.prompt.is_empty()
        || request.negative_prompt.is_some()
        || request.guidance.is_some()
        || request.true_cfg.is_some()
        || request.audio.is_some()
        || request.features.phases.is_some()
        || request.count != 1
        || !PUBLIC_GEOMETRIES.contains(&(request.width, request.height))
        || !(1..=25).contains(&frames)
        || !PUBLIC_FPS.contains(&request.fps.unwrap_or_default())
        || !(1..=30).contains(&conditioning_fps)
        || !motion.is_finite()
        || motion.fract() != 0.0
        || !(1.0..=255.0).contains(&motion)
        || !noise.is_finite()
        || noise < 0.0
        || !(1..=64).contains(&chunk)
        || !(1..=80).contains(&steps)
        || request.seed.is_none()
        || request.scheduler.is_some()
        || request.scheduler_shift.is_some()
        || unsupported_sampler
        || request.use_pid()
        || request.enhance_prompt
        || request
            .extensions
            .ltx
            .as_ref()
            .is_some_and(|ltx| ltx.use_uncensored_enhancer)
        || reference.width != request.width
        || reference.height != request.height
        || reference.width > crate::MAX_REFERENCE_DIM
        || reference.height > crate::MAX_REFERENCE_DIM
        || expected_pixels != Some(reference.pixels.len())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: request left the exact public pre-fit one-still SVD envelope",
            crate::MODEL_ID
        )));
    }
    if let Some(memory) = request.memory {
        validate_request_memory(memory)?;
    }
    Ok(())
}

fn validate_request_memory(memory: gen_core::GenerationMemory) -> gen_core::Result<()> {
    if memory.chunk_attention
        || memory.stream_transformer_blocks
        || memory.attention_chunk_size.is_some()
        || memory.transformer_window_size.is_some()
        || memory.transformer_window_component.is_some()
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: SVD supports only StagedResidency and BoundedDecode memory controls",
            crate::MODEL_ID
        )));
    }
    if memory.tile_vae_decode {
        let edge = memory
            .decode_tile_edge
            .unwrap_or(*DECODE_TILE_EDGES.last().expect("svd decode edges"));
        let overlap = memory.decode_overlap.unwrap_or(DECODE_OVERLAP);
        candle_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &candle_gen::codecs::SVD_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            Some(edge),
            Some(overlap),
        )?;
    } else if memory.decode_tile_edge.is_some() || memory.decode_overlap.is_some() {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: decode tile parameters require tile_vae_decode=true",
            crate::MODEL_ID
        )));
    }
    Ok(())
}

pub fn request_evidence_revision(
    prepared: &PreparedSvdMemory,
    request: &GenerationRequest,
) -> gen_core::Result<String> {
    validate_memory_request(request)?;
    let reference = one_reference(request)?;
    let mut hash = Sha256::new();
    hash.update(RECEIPT_VERSION.as_bytes());
    hash.update(prepared.artifact_identity.as_bytes());
    hash.update(prepared.revision.as_bytes());
    hash.update(b"candle:f32-image-encoder-unet-vae");
    hash.update(request.width.to_le_bytes());
    hash.update(request.height.to_le_bytes());
    hash.update(request.frames.unwrap().to_le_bytes());
    hash.update(request.fps.unwrap().to_le_bytes());
    let svd = request.extensions.svd.as_ref().unwrap();
    hash.update(svd.conditioning_fps.unwrap().to_le_bytes());
    hash.update(svd.motion_bucket_id.unwrap().to_bits().to_le_bytes());
    hash.update(svd.noise_aug_strength.unwrap().to_bits().to_le_bytes());
    hash.update(svd.decode_chunk_size.unwrap().to_le_bytes());
    hash.update(request.steps.unwrap().to_le_bytes());
    hash.update(request.seed.unwrap().to_le_bytes());
    hash.update(
        request
            .sampler
            .as_deref()
            .unwrap_or("native_euler")
            .as_bytes(),
    );
    hash.update(NATIVE_SCHEDULE.as_bytes());
    hash.update(reference.width.to_le_bytes());
    hash.update(reference.height.to_le_bytes());
    hash.update(Sha256::digest(&reference.pixels));
    Ok(format!(
        "{RECEIPT_VERSION}:{}:{:x}",
        prepared.artifact_identity,
        hash.finalize()
    ))
}

pub(crate) fn project_video_context(
    prepared: &PreparedSvdMemory,
    plan: &gen_core::VideoRenderPlan,
    request: &GenerationRequest,
    context: &mut MemoryRunContext,
) -> gen_core::Result<bool> {
    gen_core_family::svd::project_resident_context(
        plan,
        context,
        prepared.numeric_tier(),
        request_evidence_revision(prepared, request),
        |projected| validate_context(prepared, projected),
    )
}

fn validate_context(
    prepared: &PreparedSvdMemory,
    context: &MemoryRunContext,
) -> gen_core::Result<()> {
    prepared.ensure_unchanged()?;
    let geometry = context.geometry;
    let artifact_prefix = format!("{RECEIPT_VERSION}:{}:", prepared.artifact_identity);
    if !matches!(
        context.selection.strategy,
        MemoryStrategy::Resident | MemoryStrategy::StagedResidency | MemoryStrategy::BoundedDecode
    ) || context.mode.as_key() != "image_to_video"
        || geometry.batch != 1
        || geometry.reference_count != 1
        || !context.has_reference
        || !PUBLIC_GEOMETRIES.contains(&(geometry.width, geometry.height))
        || !(1..=25).contains(&geometry.frames)
        || context.overlay.is_some()
        || context.use_pid
        || context.has_phases
        || !context.evidence_revision.starts_with(&artifact_prefix)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: crossed SVD memory context",
            crate::MODEL_ID
        )));
    }
    if prepared
        .contract
        .engages(context.selection.strategy, MemoryStrategy::BoundedDecode)
    {
        candle_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &candle_gen::codecs::SVD_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    candle_gen::request_scope::admit(gen_core::standard_memory_strategy_safety_check(
        &prepared.contract,
        context,
        Some(prepared.tier),
        None,
    ))
}

pub fn safety_check(
    prepared: &PreparedSvdMemory,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    MemorySafetyDecision::from_validation(validate_context(prepared, context))
}

thread_local! {
    static ACTIVE_EVIDENCE: RefCell<Option<String>> = const { RefCell::new(None) };
}

pub fn validate_active_request(
    prepared: &PreparedSvdMemory,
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
                "{}: generation request does not match its admitted physical/request identity",
                crate::MODEL_ID
            )))
        }
    })
}

#[derive(Default)]
struct ActiveSvdEvidenceGuard {
    armed: bool,
}

impl ActiveSvdEvidenceGuard {
    fn arm(&mut self, evidence: String) -> gen_core::Result<()> {
        if self.armed {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: SVD request guard is already armed",
                crate::MODEL_ID
            )));
        }
        ACTIVE_EVIDENCE.with(|active| {
            if active.borrow().is_some() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: another SVD request is active on this thread",
                    crate::MODEL_ID
                )));
            }
            *active.borrow_mut() = Some(evidence);
            Ok(())
        })?;
        self.armed = true;
        Ok(())
    }

    fn clear(&mut self) {
        if self.armed {
            ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
            self.armed = false;
        }
    }
}

impl Drop for ActiveSvdEvidenceGuard {
    fn drop(&mut self) {
        self.clear();
    }
}

pub fn prepare_execution(
    prepared: &PreparedSvdMemory,
    device: candle_gen::candle_core::Device,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    validate_context(prepared, context)?;
    let sync_device = device.clone();
    let lifetimes = candle_gen::residency::ComponentLifetimes::from_residency_surface(
        &crate::route().structure.residency,
    );
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        crate::MODEL_ID,
        device,
        &prepared.contract,
        context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(0)?;
    let active_guard = Arc::new(Mutex::new(ActiveSvdEvidenceGuard::default()));
    let prepared_for_apply = prepared.clone();
    let evidence_for_apply = context.evidence_revision.clone();
    let guard_for_apply = Arc::clone(&active_guard);
    let plan = plan.with_on_apply(move |_execution, request| {
        let actual = request_evidence_revision(&prepared_for_apply, request)?;
        if actual != evidence_for_apply {
            return Err(gen_core::Error::Unsupported(format!(
                "{}: request axes crossed after admission",
                crate::MODEL_ID
            )));
        }
        candle_gen::lock_recover(&guard_for_apply).arm(actual)
    });
    Ok(Some(plan.into_handle_with_action(move |_| {
        let sync = candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(
            &candle_gen::exec_policy::CandleExecPolicy::new(sync_device.clone()),
        )
        .map_err(candle_gen::gen_core::Error::from);
        candle_gen::lock_recover(&active_guard).clear();
        sync
    })))
}

fn weights_free_numeric_tier() -> MemoryNumericTier {
    MemoryNumericTier {
        precision: Precision::Bf16,
        quant: None,
        component_precision_floors: &[],
    }
}

fn weights_free_tier(
    _spec: &LoadSpec,
    _contract: &MemoryProviderContract,
) -> gen_core::Result<MemoryNumericTier> {
    Ok(weights_free_numeric_tier())
}

fn weights_free_handshake_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    if contract.calibration.is_none()
        && (context.calibration_abi != 0
            || !context.calibration_fingerprint.is_empty()
            || context.load_shape != contract.load_shape)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: structural-estimate handshake crossed ABI, fingerprint, or load shape",
            crate::MODEL_ID
        )));
    }
    Ok(())
}

fn weights_free_route_gate(
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<()> {
    let geometry = context.geometry;
    if !matches!(
        context.selection.strategy,
        MemoryStrategy::Resident | MemoryStrategy::StagedResidency | MemoryStrategy::BoundedDecode
    ) || context.mode.as_key() != "image_to_video"
        || geometry.batch != 1
        || geometry.reference_count != 1
        || !context.has_reference
        || !PUBLIC_GEOMETRIES.contains(&(geometry.width, geometry.height))
        || !(1..=25).contains(&geometry.frames)
        || context.overlay.is_some()
        || context.use_pid
        || context.has_phases
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: crossed SVD weights-free memory context",
            crate::MODEL_ID
        )));
    }
    if contract.engages(context.selection.strategy, MemoryStrategy::BoundedDecode) {
        candle_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &candle_gen::codecs::SVD_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    Ok(())
}

const WEIGHTS_FREE_MEMORY_PROFILE: gen_core::ProviderMemoryProfile =
    gen_core::ProviderMemoryProfile {
        tier: gen_core::MemoryProfileTier::Resolved(weights_free_tier),
        gates: gen_core::MemoryProfileGates {
            before: Some(weights_free_handshake_gate),
            within: Some(weights_free_route_gate),
            after: None,
        },
        ..gen_core::ProviderMemoryProfile::STANDARD
    };

fn validate_weights_free_contract_identity(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
) -> gen_core::Result<()> {
    if !matches!(spec.weights, WeightsSource::Dir(_))
        || spec.precision != Precision::Bf16
        || spec.quantize.is_some()
        || !spec.adapters.is_empty()
        || spec.control.is_some()
        || !spec.extra_controls.is_empty()
        || spec.ip_adapter.is_some()
        || spec.pid.is_some()
        || spec.identity.is_some()
        || spec.text_encoder.is_some()
        || !matches!(
            spec.offload_policy,
            OffloadPolicy::Resident | OffloadPolicy::Sequential
        )
        || spec
            .resolved_route
            .as_deref()
            .is_some_and(|id| id != crate::MODEL_ID)
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: weights-free SVD witness requires the dense bf16 directory route",
            crate::MODEL_ID
        )));
    }
    gen_core::reject_unknown_components(spec, &[], crate::MODEL_ID)?;
    let expected = crate::route().weights_free_memory_contract(spec)?;
    if expected != *contract {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: caller contract differs from the SVD weights-free witness",
            crate::MODEL_ID
        )));
    }
    Ok(())
}

fn registered_safety_check(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> MemorySafetyDecision {
    if contract.asset_facts == MemoryAssetFacts::default() {
        if let Err(error) = validate_weights_free_contract_identity(spec, contract) {
            return MemorySafetyDecision::rejected(error);
        }
        return gen_core::standard_registered_safety_check(
            &WEIGHTS_FREE_MEMORY_PROFILE,
            spec,
            contract,
            context,
        );
    }
    match PreparedSvdMemory::prepare(spec) {
        Ok(prepared) if prepared.contract == *contract => safety_check(&prepared, context),
        Ok(_) => MemorySafetyDecision::Reject {
            reason: format!(
                "{}: provider contract crossed its sealed artifact",
                crate::MODEL_ID
            ),
        },
        Err(error) => MemorySafetyDecision::rejected(error),
    }
}

fn registered_valid_fixtures(
    _spec: &LoadSpec,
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
    let context = MemoryRunContext {
        reference_resources: None,
        low_res_start: None,
        selection: contract.representative_selection(
            strategy,
            weights_free_numeric_tier(),
            false,
        )?,
        optimization_authority: MemoryOptimizationAuthority::Estimated,
        calibration_abi: 0,
        calibration_fingerprint: String::new(),
        load_shape: contract.load_shape,
        mode: MemoryMode::Other("image_to_video".into()),
        has_reference: true,
        use_pid: false,
        has_phases: false,
        geometry: MemoryGeometry {
            width: PUBLIC_GEOMETRIES[0].0,
            height: PUBLIC_GEOMETRIES[0].1,
            batch: 1,
            frames: 25,
            reference_count: 1,
        },
        overlay: None,
        budget: MemoryBudget {
            total_bytes: 32 * 1024 * 1024 * 1024,
            committed_bytes: 0,
            reclaimable_bytes: 0,
            reserved_headroom_bytes: 0,
        },
        predicted_peak_bytes: 8 * 1024 * 1024 * 1024,
        cache_state: MemoryCacheState::Cold,
        evidence_revision: "svd-candle-structural-estimate".to_owned(),
    };
    let mut fixture = MemoryBehaviorFixture::new(context);
    fixture.request.width = PUBLIC_GEOMETRIES[0].0;
    fixture.request.height = PUBLIC_GEOMETRIES[0].1;
    fixture.request.frames = Some(25);
    fixture.request.video_mode = Some(gen_core::VideoMode::ImageToVideo);
    Ok(vec![fixture])
}

fn weights_free_execution(
    _provider_id: &'static str,
    _spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
    _loaded_tier: MemoryNumericTier,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    let lifetimes = candle_gen::residency::ComponentLifetimes::from_residency_surface(
        &crate::route().structure.residency,
    );
    let plan = candle_gen::request_scope::CandleExecutionPlan::from_contract(
        crate::MODEL_ID,
        candle_gen::candle_core::Device::Cpu,
        contract,
        context,
    )?
    .with_component_lifetimes(Some(lifetimes))
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(0)?;
    Ok(Some(plan.into_handle()))
}

fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<gen_core::MemoryRunHandle<'static>>> {
    if contract.asset_facts == MemoryAssetFacts::default() {
        validate_weights_free_contract_identity(spec, contract)?;
        return gen_core::standard_prepare_execution(
            &WEIGHTS_FREE_MEMORY_PROFILE,
            crate::MODEL_ID,
            spec,
            contract,
            context,
            weights_free_execution,
        );
    }
    let prepared = PreparedSvdMemory::prepare(spec)?;
    if prepared.contract != *contract {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: provider contract crossed its sealed artifact",
            crate::MODEL_ID
        )));
    }
    prepare_execution(&prepared, candle_gen::default_device()?, context)
}

pub const MEMORY_REGISTRATION: gen_core::MemoryRegistration = gen_core::MemoryRegistration {
    provider_id: crate::MODEL_ID,
    contract: memory_strategy_contract,
    safety_check: registered_safety_check,
};

pub(crate) const fn memory_execution() -> gen_core::MemoryExecutionRegistration {
    gen_core::MemoryExecutionRegistration {
        provider_id: crate::MODEL_ID,
        valid_fixtures: registered_valid_fixtures,
        prepare_execution: registered_prepare_execution,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::gen_core::{
        Conditioning, Image, MemoryRunOutcome, MemoryStrategySupport, OffloadPolicy, Quant,
    };

    fn write_safetensors(path: &Path, shape: &[usize], fp16: bool) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let width = if fp16 { 2 } else { 4 };
        let bytes = shape.iter().product::<usize>() * width;
        let mut json = serde_json::to_vec(&serde_json::json!({
            "weight": {"dtype": if fp16 { "F16" } else { "F32" }, "shape": shape, "data_offsets": [0, bytes]}
        })).unwrap();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut output = (json.len() as u64).to_le_bytes().to_vec();
        output.extend(json);
        output.resize(output.len() + bytes, 7);
        std::fs::write(path, output).unwrap();
    }

    fn fixture() -> (tempfile::TempDir, LoadSpec) {
        fixture_under("models--stabilityai--stable-video-diffusion-img2vid-xt")
    }

    /// The same complete, readable SVD snapshot, published under an arbitrary repository dir. Used
    /// to build a *real* decoy — a crossed-repo assertion against a path that does not exist proves
    /// only that `canonicalize` fails.
    fn fixture_under(repo_dir: &str) -> (tempfile::TempDir, LoadSpec) {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp
            .path()
            .join(repo_dir)
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        for relative in EXPECTED_TENSOR_INVENTORY {
            let shape: &[usize] = if relative.starts_with("image_encoder") {
                &[2, 3]
            } else if relative.starts_with("unet") {
                &[3, 5]
            } else {
                &[5, 7]
            };
            write_safetensors(&root.join(relative), shape, relative.contains("fp16"));
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(root))
            .with_resolved_route(crate::MODEL_ID)
            .with_offload_policy(OffloadPolicy::Resident);
        prepare_load_spec(&mut spec).unwrap();
        (tmp, spec)
    }

    #[test]
    fn selected_resident_context_binds_the_shipping_single_still_without_repricing() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let mut req = request();
        let revision = request_evidence_revision(&prepared, &req).unwrap();
        req.video_mode = None;
        let plan = crate::provider_registry()
            .unwrap()
            .compile_video_plan(crate::MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        let mut context = gen_core::MemoryRunContext {
            selection: prepared
                .contract
                .representative_selection(MemoryStrategy::Resident, prepared.numeric_tier(), false)
                .unwrap(),
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: String::new(),
            load_shape: prepared.contract.load_shape,
            mode: gen_core::MemoryMode::Other("image_to_video".into()),
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: plan.geometry(),
            reference_resources: None,
            overlay: Some("provider_video_mode:image_to_video".into()),
            budget: gen_core::MemoryBudget {
                total_bytes: 8192,
                committed_bytes: 512,
                reclaimable_bytes: 128,
                reserved_headroom_bytes: 256,
            },
            predicted_peak_bytes: 2048,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: "selector".into(),
            low_res_start: None,
        };
        let mut expected = context.clone();
        expected.overlay = None;
        expected.evidence_revision = revision;
        assert!(project_video_context(&prepared, &plan, &req, &mut context).unwrap());
        assert_eq!(context, expected);
        validate_context(&prepared, &context).unwrap();
        let bound = plan.bind_admission(&spec, Some(&context), &req).unwrap();
        bound
            .check_provider(
                &crate::descriptor(),
                Some(&gen_core::RenderLoadBinding::from_video_spec(&spec)),
            )
            .unwrap();
        let mut crossed = context.clone();
        crossed.mode = gen_core::MemoryMode::Edit;
        let original = crossed.clone();
        assert!(project_video_context(&prepared, &plan, &req, &mut crossed).is_err());
        assert_eq!(crossed, original);
        context.geometry.frames += 1;
        assert!(project_video_context(&prepared, &plan, &req, &mut context).is_err());
        req.video_mode = Some("replacement".into());
        assert!(!project_video_context(&prepared, &plan, &req, &mut expected).unwrap());
    }

    #[test]
    fn registered_video_plan_uses_actual_source_latent_and_decoder_geometry() {
        let registry = crate::provider_registry().unwrap();
        let spec = LoadSpec::new(WeightsSource::Dir("/unloaded-svd".into()));
        let mut req = GenerationRequest {
            width: 256,
            height: 320,
            frames: Some(5),
            steps: Some(3),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 3,
                    height: 2,
                    pixels: vec![7; 18],
                },
                strength: None,
            }],
            extensions: candle_gen::gen_core::FamilyExtensions {
                svd: Some(candle_gen::gen_core::SvdExtension {
                    decode_chunk_size: Some(64),
                    ..Default::default()
                }),
                ..Default::default()
            },
            ..Default::default()
        };
        let plan = registry
            .compile_video_plan(crate::MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        let layout = plan.layout();
        assert_eq!(layout.domain, candle_gen::default_memory_budget_domain());
        assert_eq!(
            layout.output,
            gen_core::MemoryGeometry {
                width: 256,
                height: 320,
                frames: 5,
                batch: 1,
                reference_count: 1
            }
        );
        assert_eq!(layout.admission, layout.output);
        assert_eq!(layout.phases.len(), 1);
        let phase = &layout.phases[0];
        assert_eq!(phase.identity.geometry, layout.output);
        assert_eq!(
            (
                phase.latent_frames,
                phase.decoded_frames,
                phase.decode_chunk_frames
            ),
            (5, 5, 5)
        );
        let rgb_frame = 256 * 320 * 3;
        assert_eq!(phase.decoded_tensor_bytes, 5 * 29 * rgb_frame);
        assert_eq!(layout.output_conversion.device_bytes, 5 * 8 * rgb_frame);
        assert_eq!(layout.output_conversion.host_bytes, 6 * rgb_frame);
        use gen_core::MemoryBudgetDomain::{DeviceVram, HostRam, UnifiedMemory};
        for budget in [DeviceVram, HostRam, UnifiedMemory] {
            let expected = match (layout.domain, budget) {
                (DeviceVram, HostRam) => 18 + 11 * rgb_frame,
                (DeviceVram, DeviceVram) => 5 * 29 * rgb_frame,
                (device, queried) if device == queried => 18 + 5 * 29 * rgb_frame,
                _ => 0,
            };
            assert_eq!(plan.minimum_decode_live_bytes(budget).unwrap(), expected);
        }
        assert_eq!(phase.latent_bytes, 5 * 32 * 40 * 4 * 4);
        let embed = 1024 * 4;
        let ids = 3 * 4;
        let guidance = 5 * 4;
        assert_eq!(
            phase.retained_bytes,
            2 * (phase.latent_bytes + embed) + ids + guidance
        );
        assert_eq!(phase.source, 0..5);
        assert_eq!(
            layout
                .references
                .iter()
                .map(|r| (r.role, r.width, r.height, r.frames))
                .collect::<Vec<_>>(),
            [
                ("source", 3, 2, 1),
                ("image_encoder", 224, 224, 1),
                ("vae_encoder", 256, 320, 1)
            ]
        );
        let generator = registry.load(crate::MODEL_ID, &spec).unwrap();
        plan.check_provider(generator.descriptor(), generator.video_load_binding())
            .unwrap();
        assert!(generator
            .video_memory_evidence_tier(&plan, &req)
            .unwrap()
            .is_none());
        req.guidance = Some(1.0);
        let cond_only = registry
            .compile_video_plan(crate::MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        assert_eq!(
            cond_only.layout().phases[0].retained_bytes,
            phase.latent_bytes + embed + ids
        );
        assert!(generator.video_memory_evidence_tier(&plan, &req).is_err());
        req.guidance = None;
        req.sampler = Some("euler".into());
        assert!(plan.bind_admission(&spec, None, &req).is_err());
        req.extensions.svd_mut().decode_chunk_size = Some(1);
        req.frames = None;
        let other = registry
            .compile_video_plan(crate::MODEL_ID, &spec, &req)
            .unwrap()
            .unwrap();
        assert_eq!(
            (
                other.layout().output.frames,
                other.layout().phases[0].decode_chunk_frames
            ),
            (25, 1)
        );
        assert_eq!(
            other.layout().phases[0].decoded_tensor_bytes,
            29 * rgb_frame
        );
        assert_eq!(other.layout().output_conversion.device_bytes, 8 * rgb_frame);
        assert_eq!(other.layout().output_conversion.host_bytes, 2 * rgb_frame);
        if let Conditioning::Reference { image, .. } = &mut req.conditioning[0] {
            image.pixels[0] ^= 1;
        }
        assert!(other.bind_admission(&spec, None, &req).is_err());
        req.conditioning.push(req.conditioning[0].clone());
        assert!(registry
            .compile_video_plan(crate::MODEL_ID, &spec, &req)
            .is_err());
    }

    #[test]
    fn physical_facts_are_all_f32_and_expose_staged_and_bounded_decode() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        assert_eq!(prepared.contract.asset_facts.conditioning_bytes, 24);
        assert_eq!(prepared.contract.asset_facts.transformer_bytes, 60);
        assert_eq!(prepared.contract.asset_facts.decoder_bytes, 140);
        assert_eq!(prepared.contract.asset_facts.base_bytes, 224);
        assert_eq!(prepared.numeric_tier().precision, Precision::Fp32);
        assert!(prepared.contract.conformance_errors().is_empty());
        for strategy in MemoryStrategy::ALL {
            let expected = match strategy {
                MemoryStrategy::Resident | MemoryStrategy::BoundedDecode => {
                    MemoryStrategySupport::Implemented
                }
                _ => MemoryStrategySupport::Missing,
            };
            assert_eq!(
                prepared.contract.capability(strategy).unwrap().support,
                expected,
                "resident offload strategy {strategy:?}"
            );
        }

        let mut sequential_spec = spec.clone();
        sequential_spec.offload_policy = OffloadPolicy::Sequential;
        let sequential = PreparedSvdMemory::prepare(&sequential_spec).unwrap();
        assert!(sequential.contract.conformance_errors().is_empty());
        for strategy in MemoryStrategy::ALL {
            let expected = match strategy {
                MemoryStrategy::Resident
                | MemoryStrategy::StagedResidency
                | MemoryStrategy::BoundedDecode => MemoryStrategySupport::Implemented,
                _ => MemoryStrategySupport::Missing,
            };
            assert_eq!(
                sequential.contract.capability(strategy).unwrap().support,
                expected,
                "sequential offload strategy {strategy:?}"
            );
        }
    }

    #[test]
    fn weights_free_witness_covers_dense_resident_and_sequential_load_shapes() {
        let route = crate::route();
        let surfaces = route.memory_contract_surface_specs().unwrap();
        assert_eq!(surfaces.len(), 4);
        for surface in surfaces {
            let contract = route.weights_free_memory_contract(&surface.spec).unwrap();
            assert_eq!(contract.provider_id, crate::MODEL_ID);
            assert_eq!(contract.asset_facts, MemoryAssetFacts::default());
            assert!(contract.conformance_errors().is_empty());
            let staged_expected = if surface.selector.offload_policy == OffloadPolicy::Sequential {
                MemoryStrategySupport::Implemented
            } else {
                MemoryStrategySupport::Missing
            };
            for capability in &contract.strategies {
                let expected = match capability.strategy {
                    MemoryStrategy::Resident | MemoryStrategy::BoundedDecode => {
                        MemoryStrategySupport::Implemented
                    }
                    MemoryStrategy::StagedResidency => staged_expected.clone(),
                    _ => MemoryStrategySupport::Missing,
                };
                assert_eq!(
                    capability.support,
                    expected,
                    "{} {:?}",
                    surface.selector.id(),
                    capability.strategy
                );
            }
        }
        let witness_spec = || {
            LoadSpec::new(WeightsSource::Dir(
                "/__sceneworks_memory_contract_surface__".into(),
            ))
        };
        assert!(route
            .weights_free_memory_contract(&witness_spec().with_quant(Quant::Q4))
            .is_err());
        assert!(route
            .weights_free_memory_contract(
                &witness_spec().with_offload_policy(OffloadPolicy::Sequential)
            )
            .is_ok());
    }

    /// AC (epic SC-22657, E2): the SVD contract publishes the architecture axes of the config the
    /// loader actually instantiates, declares the three that a UNet structurally lacks, and the
    /// weights-free surface publishes none of them.
    #[test]
    fn architecture_facts_match_the_loader_config_and_pass_conformance() {
        let (_tmp, spec) = fixture();
        let contract = crate::route()
            .derive_memory_contract_with_overrides(
                &spec,
                RouteMemoryDerivationMode::Production,
                RouteMemoryRuntimeFacts {
                    architecture_facts_override: Some(architecture_facts_from_snapshot(
                        crate::MODEL_ID,
                        match &spec.weights {
                            WeightsSource::Dir(root) => root,
                            WeightsSource::File(path) => path,
                        },
                        &spec,
                    )),
                    ..Default::default()
                },
            )
            .unwrap();
        assert_eq!(
            contract.architecture_facts,
            gen_core::MemoryArchitectureFacts {
                // Structurally absent: `UnetConfig::num_attention_heads` is per stage
                // (`[5, 10, 20, 20]`) — there is no single uniform head count to declare.
                attention_heads: None,
                // Uniform even though the head count is not: every stage's
                // `block_out_channels[i] / num_attention_heads[i]` is 64.
                head_dim: Some(64),
                // Structurally absent: a UNet is not a uniform stack of transformer blocks.
                transformer_blocks: None,
                // Structurally absent: the UNet consumes the latent directly; no patchification.
                patch_size: None,
                // `VaeConfig::latent_channels`.
                latent_channels: Some(4),
                // `SvdVae::VAE_TILING.spatial_scale` (four `block_out_channels` stages).
                vae_spatial_scale: Some(8),
                // A real value, not a placeholder: `AutoencoderKLTemporalDecoder` is a 2-D encoder
                // with a temporal decoder, so pixel frames map 1:1 onto latent frames.
                vae_temporal_scale: Some(1),
                // `crate::dense_dtype()` — f32 by default; the only dtype that renders correctly.
                activation_dtype_width: Some(4),
                attention_score_budget_elements: None,
            }
        );
        assert!(contract.architecture_facts.has_declared_architecture_axis());
        gen_core_testkit::assert_memory_contract_facts_conform(&contract);

        // The registry surface names a sentinel that is not on disk.
        let route = crate::route();
        for surface in route.memory_contract_surface_specs().unwrap() {
            let weights_free = route.weights_free_memory_contract(&surface.spec).unwrap();
            assert!(weights_free.architecture_facts.is_empty());
        }
    }

    #[test]
    fn mutation_and_inventory_drift_fail_closed() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let root = match &spec.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        let path = root.join(SELECTED_FILES[0].0);
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(&path, bytes).unwrap();
        assert!(prepared.ensure_unchanged().is_err());

        let (_tmp, spec) = fixture();
        let root = match &spec.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        write_safetensors(&root.join("vae/extra.safetensors"), &[1], false);
        assert!(PreparedSvdMemory::prepare(&spec).is_err());
    }

    /// `components()` runs `ensure_unchanged` on every generate. The stat pin re-checks every
    /// call; the full byte-for-byte digest of a multi-GB snapshot must not.
    #[test]
    fn the_snapshot_content_digest_is_hashed_once_per_loaded_artifact() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let root = match &spec.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        let path = root.join(SELECTED_FILES[0].0);

        // Rewrite the file with the SAME bytes: the content digest is unchanged, so only the stat
        // pin can notice. It does — the guard stays closed without re-hashing.
        let bytes = std::fs::read(&path).unwrap();
        std::fs::write(&path, &bytes).unwrap();
        assert!(prepared.ensure_unchanged().is_err());

        // A clone shares the verification state (the request scope owns a clone of the receipt).
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let scoped = prepared.clone();
        prepared.ensure_unchanged().unwrap();
        scoped.ensure_unchanged().unwrap();
        assert!(prepared.digest_verified.load(Ordering::Acquire));
        assert!(scoped.digest_verified.load(Ordering::Acquire));
    }

    fn request() -> GenerationRequest {
        GenerationRequest {
            prompt: String::new(),
            width: 1024,
            height: 576,
            count: 1,
            seed: Some(17),
            steps: Some(25),
            sampler: Some("heun".into()),
            conditioning: vec![Conditioning::Reference {
                image: Image {
                    width: 1024,
                    height: 576,
                    pixels: vec![7; 1024 * 576 * 3],
                },
                strength: None,
            }],
            frames: Some(25),
            fps: Some(7),
            video_mode: Some("image_to_video".into()),
            extensions: candle_gen::gen_core::FamilyExtensions {
                svd: Some(candle_gen::gen_core::SvdExtension {
                    conditioning_fps: Some(7),
                    motion_bucket_id: Some(127.0),
                    noise_aug_strength: Some(0.02),
                    decode_chunk_size: Some(8),
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn repository_tier_overlay_and_request_identity_are_exact() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let mut request = request();
        let baseline = request_evidence_revision(&prepared, &request).unwrap();
        request.seed = Some(18);
        assert_ne!(
            baseline,
            request_evidence_revision(&prepared, &request).unwrap()
        );
        request.conditioning.push(request.conditioning[0].clone());
        assert!(validate_memory_request(&request).is_err());

        let mut invalid = request.clone();
        invalid.conditioning.pop();
        invalid.conditioning.push(Conditioning::Reference {
            image: Image {
                width: 1024,
                height: 576,
                pixels: vec![7; 1024 * 576 * 3 - 1],
            },
            strength: None,
        });
        assert!(validate_memory_request(&invalid).is_err());
        let mut invalid = request.clone();
        invalid.sampler = Some("not-a-sampler".into());
        assert!(validate_memory_request(&invalid).is_err());

        let mut quantized = spec.clone();
        quantized.quantize = Some(Quant::Q4);
        assert!(PreparedSvdMemory::prepare(&quantized).is_err());
        let mut overlay = spec.clone();
        overlay.ip_adapter = Some(WeightsSource::Dir(PathBuf::from("overlay")));
        assert!(PreparedSvdMemory::prepare(&overlay).is_err());
        // A crossed repository, as a REAL, readable, byte-identical snapshot. The old assertion
        // pointed at a nonexistent path, so it passed on `canonicalize` failing and said nothing
        // about repository identity.
        let (_decoy_tmp, decoy_spec) = fixture_under("models--other--repo");
        let decoy_root = match &decoy_spec.weights {
            WeightsSource::Dir(root) => root.clone(),
            _ => unreachable!(),
        };
        assert!(
            decoy_root.is_dir(),
            "the decoy snapshot must actually exist"
        );
        let canonical_root = match &spec.weights {
            WeightsSource::Dir(root) => root.clone(),
            _ => unreachable!(),
        };
        // `repository_revision` recognizes the canonical repo dir and falls back to a
        // path-derived `local:` identity for anything else — that is the discriminator.
        let canonical_revision = repository_revision(&canonical_root).unwrap();
        let decoy_revision = repository_revision(&decoy_root).unwrap();
        assert_eq!(
            canonical_revision,
            "0123456789abcdef0123456789abcdef01234567"
        );
        assert!(decoy_revision.starts_with("local:"), "{decoy_revision}");
        assert_ne!(canonical_revision, decoy_revision);

        // The decoy prepares (it is a complete snapshot) but seals a DIFFERENT artifact identity,
        // so a receipt minted against the canonical repo can never match it.
        let canonical = PreparedSvdMemory::prepare(&spec).unwrap();
        let decoy = PreparedSvdMemory::prepare(&decoy_spec).unwrap();
        assert_ne!(canonical.artifact_identity, decoy.artifact_identity);
        assert_ne!(canonical.revision, decoy.revision);

        // ...and the canonical spec's sealed pins do not cover the decoy's files.
        let mut crossed_repo = spec.clone();
        crossed_repo.weights = WeightsSource::Dir(decoy_root);
        assert!(PreparedSvdMemory::prepare(&crossed_repo).is_err());
    }

    #[test]
    fn prepare_execution_arms_and_clears_active_evidence_on_finish_and_drop() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let mut req = request();
        let mut context = gen_core::MemoryRunContext {
            selection: prepared
                .contract
                .representative_selection(MemoryStrategy::Resident, prepared.numeric_tier(), false)
                .unwrap(),
            optimization_authority: gen_core::MemoryOptimizationAuthority::Resident,
            calibration_abi: gen_core::MEMORY_CALIBRATION_ABI,
            calibration_fingerprint: String::new(),
            load_shape: prepared.contract.load_shape,
            mode: gen_core::MemoryMode::Other("image_to_video".into()),
            has_reference: true,
            use_pid: false,
            has_phases: false,
            geometry: gen_core::MemoryGeometry {
                width: req.width,
                height: req.height,
                frames: req.frames.unwrap(),
                batch: req.count,
                reference_count: 1,
            },
            reference_resources: None,
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 8192,
                committed_bytes: 512,
                reclaimable_bytes: 128,
                reserved_headroom_bytes: 256,
            },
            predicted_peak_bytes: 2048,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: request_evidence_revision(&prepared, &req).unwrap(),
            low_res_start: None,
        };

        let mut handle =
            prepare_execution(&prepared, candle_gen::candle_core::Device::Cpu, &context)
                .unwrap()
                .unwrap();
        // Crossed request axes refuse before arming TLS.
        let mut crossed_req = req.clone();
        crossed_req.seed = Some(999);
        assert!(handle.apply_to_request(&mut crossed_req).is_err());
        assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_none()));

        handle.apply_to_request(&mut req).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_some()));
        // Validating active request succeeds when request carries memory; another concurrent
        // preparation cannot arm while active.
        let mut active_req = req.clone();
        active_req.memory = Some(gen_core::GenerationMemory::default());
        validate_active_request(&prepared, &active_req).unwrap();
        let mut second =
            prepare_execution(&prepared, candle_gen::candle_core::Device::Cpu, &context)
                .unwrap()
                .unwrap();
        assert!(second.apply_to_request(&mut req).is_err());
        drop(second);
        // Dropping the unarmed second handle must not clear the first handle's armed evidence.
        assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_some()));

        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_none()));

        // Drop cleanup clears TLS when finish() is skipped.
        context.evidence_revision = request_evidence_revision(&prepared, &req).unwrap();
        {
            let mut drop_handle =
                prepare_execution(&prepared, candle_gen::candle_core::Device::Cpu, &context)
                    .unwrap()
                    .unwrap();
            drop_handle.apply_to_request(&mut req).unwrap();
            assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_some()));
        }
        assert!(ACTIVE_EVIDENCE.with(|a| a.borrow().is_none()));
    }
}
