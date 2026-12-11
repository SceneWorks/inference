//! Exact, estimate-backed Resident memory authority for the public SVD-XT image-to-video route.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;

#[cfg(test)]
use mlx_gen::gen_core::MemoryRunOutcome;
use mlx_gen::gen_core::{
    self, ComponentLifetimes, GenerationRequest, LoadShape, LoadSpec, MemoryAssetFacts,
    MemoryBehaviorFixture, MemoryBudget, MemoryCacheState, MemoryContractSurfaceSelector,
    MemoryContractSurfaceTier, MemoryFormulaVariable, MemoryGeometry, MemoryMode,
    MemoryNumericTier, MemoryOptimizationAuthority, MemoryPhase, MemoryProviderContract,
    MemoryRunContext, MemoryRunHandle, MemorySafetyDecision, MemoryStrategy, MemoryStrategySupport,
    OffloadPolicy, Precision, ResidentRequestMemory, RouteAttentionMemorySpec,
    RouteBlockStackMemorySpec, RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec,
    RouteControlOverlayRule, RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec,
    RouteMemoryBackendSpec, RouteMemoryContractSpec, RouteMemoryDerivationMode,
    RouteMemoryFormulaSpec, RouteMemoryLoadRules, RouteMemoryRuntimeFacts,
    RouteMemorySurfaceUniverse, RouteOverlayDirRule, RouteStagedResidencyMode,
    RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease, WeightsSource,
};
use sha2::{Digest, Sha256};

pub const CANONICAL_REPOSITORY: &str = "stabilityai/stable-video-diffusion-img2vid-xt";
pub const PUBLIC_GEOMETRIES: &[(u32, u32)] = &[(1024, 576), (576, 1024)];
pub const PUBLIC_FPS: &[u32] = &[6, 7, 8, 10, 12, 25];
pub const NATIVE_SCHEDULE: &str = "svd-edm-karras-v-prediction";
pub use crate::vae::{DECODE_OVERLAP, DECODE_TILE_EDGES};
const SVD_DECODE_OVERLAPS: &[u32] = &[DECODE_OVERLAP];
const RECEIPT_VERSION: &str = "svd-mlx-resident-v1";
const EXPECTED_TENSOR_INVENTORY: &[&str] = &[
    "image_encoder/model.fp16.safetensors",
    "image_encoder/model.safetensors",
    "unet/diffusion_pytorch_model.fp16.safetensors",
    "unet/diffusion_pytorch_model.safetensors",
    "vae/diffusion_pytorch_model.fp16.safetensors",
    "vae/diffusion_pytorch_model.safetensors",
];
const SELECTED_FILES: &[(&str, u64, Component)] = &[
    (
        "image_encoder/model.fp16.safetensors",
        2,
        Component::Conditioning,
    ),
    (
        "unet/diffusion_pytorch_model.fp16.safetensors",
        2,
        Component::Transformer,
    ),
    (
        "vae/diffusion_pytorch_model.safetensors",
        4,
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

    // SceneWorks deliberately supports SCENEWORKS_MLX_SVD_DIR for a complete local snapshot.
    // Such a copy has no trustworthy HF commit directory, so bind its canonical path here and its
    // complete selected-file contents below rather than either rejecting it or inventing a commit.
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
    if spec.precision != Precision::Bf16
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

impl PreparedSvdMemory {
    pub fn prepare(spec: &LoadSpec) -> gen_core::Result<Self> {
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
        for &(relative, width, component) in SELECTED_FILES {
            let path = root.join(relative);
            let absolute = std::path::absolute(&path)?;
            let pin = if spec.prepared_file_pins().is_prepared() {
                spec.prepared_file_pins()
                    .get(&absolute)
                    .cloned()
                    .ok_or_else(|| {
                        gen_core::Error::Unsupported(format!(
                            "{}: prepared receipt is missing {relative}",
                            crate::MODEL_ID
                        ))
                    })?
            } else {
                gen_core::PinnedWeightsFile::pin(&path)?
            };
            pin.ensure_unchanged()?;
            let resident_bytes =
                mlx_gen::asset_facts::projected_float_component_bytes(&path, width)?;
            if resident_bytes == 0 {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: {relative} has zero resident bytes",
                    crate::MODEL_ID
                )));
            }
            // The pin's acquisition-time digest: hashed once per file identity (and shared with
            // the prepare-time pin), never re-read here.
            let digest =
                mlx_gen::gen_core::snapshot_inventory::hex_lower(&pin.content_or_identity_digest());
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
            precision: Precision::Bf16,
            quant: None,
            component_precision_floors: &[],
        };
        let runtime = RouteMemoryRuntimeFacts {
            asset_facts: facts,
            resident_components: Vec::new(),
            replace_resident_components: false,
            include_overlay_variable: None,
            calibration_override: None,
            streamable_override: None,
            phase_facts_override: None,
            architecture_facts_override: None,
            resolved_quant_override: None,
        };
        let contract = crate::model::route_svd().derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime,
        )?;
        Ok(Self {
            contract,
            artifact_identity,
            revision,
            tier,
            root: root.to_path_buf(),
            files,
        })
    }

    /// Cheap admission re-check: tensor inventory, each sealed file's replacement-sensitive pin
    /// (entry, parent chain, resolution and target, including `ctime`), and header geometry. The
    /// content digest was proven once when the file was sealed; a content write moves the pin.
    pub fn ensure_unchanged(&self) -> gen_core::Result<()> {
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
        for file in &self.files {
            file.pin.ensure_unchanged()?;
            let path = self.root.join(file.relative);
            let width = SELECTED_FILES
                .iter()
                .find_map(|(relative, width, _)| (*relative == file.relative).then_some(*width))
                .expect("sealed selected file");
            let resident = mlx_gen::asset_facts::projected_float_component_bytes(&path, width)?;
            if resident != file.resident_bytes {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: {} tensor geometry changed after admission",
                    crate::MODEL_ID,
                    file.relative
                )));
            }
        }
        Ok(())
    }

    pub fn numeric_tier(&self) -> MemoryNumericTier {
        self.tier
    }
}

/// One latent unit per output frame: SVD's encoder is 2-D per frame and its temporal decoder
/// compresses nothing, so no `VaeTiling` models it (`vae_tiling("svd_xt")` is `None`).
const TEMPORAL_SCALE: u32 = 1;

/// Architecture axes for the SVD-XT route (epic SC-22657, E2).
///
/// [`UnetConfig`](crate::config::UnetConfig) and [`VaeConfig`](crate::config::VaeConfig) are static
/// defaults constructed at load — this crate deliberately has no disk-JSON override path — so they
/// are exactly the config the loader parses.
///
/// Three axes are declared structurally absent rather than invented:
///
/// * `attention_heads` — SVD's denoiser is a conv `UNetSpatioTemporalConditionModel`, whose head
///   count is 5/10/20/20 across its four resolutions; no scalar is the honest answer. The *width* is
///   uniform (320/5 = 640/10 = 1280/20 = 64) and is published instead.
/// * `transformer_blocks` — likewise: a conv U-Net stacks no uniform transformer trunk.
/// * `patch_size` — a conv U-Net patchifies nothing.
///
/// `vae_temporal_scale` is a real `Some(1)`: one latent unit IS one output frame.
fn architecture_facts() -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let unet = crate::config::UnetConfig::default();
    let vae = crate::config::VaeConfig::default();
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: None,
        head_dim: uniform_head_dim(&unet),
        transformer_blocks: None,
        patch_size: None,
        latent_channels: mlx_gen::architecture_facts::axis(crate::model::LATENT_CHANNELS),
        vae_spatial_scale: mlx_gen::architecture_facts::vae_spatial_scale_from_stages(
            vae.block_out_channels.len(),
        ),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(TEMPORAL_SCALE),
        // `model.rs` maps `Precision::Bf16` to `Dtype::Float16` for the U-Net and image encoder.
        activation_dtype_width: Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH),
        attention_score_budget_elements: None,
    }
}

/// The per-head channel width, published only when every U-Net resolution agrees on it.
///
/// A length mismatch between `block_out_channels` and `num_attention_heads` declines the axis
/// rather than zipping: `zip` stops at the shorter vector, so a config that lists a head count for
/// only some resolutions would publish "every resolution agrees" on the basis of a prefix, while
/// the resolutions it never looked at could disagree. A config that cannot pair its two vectors is
/// not a uniform-head stack; it is one this derivation does not understand.
fn uniform_head_dim(unet: &crate::config::UnetConfig) -> Option<u32> {
    if unet.block_out_channels.len() != unet.num_attention_heads.len() {
        return None;
    }
    let mut widths = unet
        .block_out_channels
        .iter()
        .zip(unet.num_attention_heads.iter())
        .map(|(dim, heads)| mlx_gen::architecture_facts::head_dim(*dim, *heads));
    let first = widths.next()??;
    widths.all(|width| width == Some(first)).then_some(first)
}

const SVD_SURFACES: &[MemoryContractSurfaceSelector] = &[
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: gen_core::OffloadPolicy::Resident,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: gen_core::OffloadPolicy::Resident,
        load_shape: LoadShape::DeferredMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: gen_core::OffloadPolicy::Sequential,
        load_shape: LoadShape::EagerMaterialization,
    },
    MemoryContractSurfaceSelector {
        tier: MemoryContractSurfaceTier::Bf16,
        offload_policy: gen_core::OffloadPolicy::Sequential,
        load_shape: LoadShape::DeferredMaterialization,
    },
];

const SVD_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
];

fn static_architecture_facts() -> RouteStaticArchitectureFacts {
    let arch = architecture_facts();
    RouteStaticArchitectureFacts {
        attention_heads: arch.attention_heads,
        head_dim: arch.head_dim,
        transformer_blocks: arch.transformer_blocks,
        patch_size: arch.patch_size,
        latent_channels: arch.latent_channels,
        vae_spatial_scale: arch.vae_spatial_scale,
        vae_temporal_scale: arch.vae_temporal_scale,
        activation_dtype_width: arch.activation_dtype_width,
    }
}

pub(crate) fn svd_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::Custom(SVD_SURFACES),
        backend: RouteMemoryBackendSpec::MlxMetal {
            bounded_wired_residency: false,
            lazy_or_mmap_materialization: true,
            explicit_evaluation_and_synchronization: true,
            cache_eviction: true,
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
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::None,
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_architecture_facts()),
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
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
        lifecycle_phases_override: Some(&[
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ]),
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub fn memory_strategy_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    PreparedSvdMemory::prepare(spec).map(|prepared| prepared.contract)
}

/// Weights-free registry contract derived from [`crate::model::route_svd()`].
/// Production admission still uses [`memory_strategy_contract`] and its sealed physical facts.
#[cfg(test)]
fn weights_free_resident_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    if !matches!(
        spec.offload_policy,
        gen_core::OffloadPolicy::Resident | gen_core::OffloadPolicy::Sequential
    ) {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: witness only covers the dense bf16 catalog surface",
            crate::MODEL_ID
        )));
    }
    crate::model::route_svd().weights_free_memory_contract(spec)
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
        .is_some_and(|sampler| !mlx_gen::curated_sampler_names().contains(&sampler));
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
        || reference.width == 0
        || reference.height == 0
        || reference.width > crate::model::MAX_REFERENCE_DIM
        || reference.height > crate::model::MAX_REFERENCE_DIM
        || expected_pixels != Some(reference.pixels.len())
    {
        return Err(gen_core::Error::Unsupported(format!(
            "{}: request left the exact public promptless one-still SVD envelope",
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
        mlx_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &mlx_gen::codecs::SVD_TILING_LAW,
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
    hash.update(b"mlx:bf16-sentinel:f16-unet-image-encoder:f32-vae");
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
        mlx_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &mlx_gen::codecs::SVD_TILING_LAW,
            DECODE_TILE_EDGES,
            DECODE_OVERLAP,
            context.selection.parameters.decode_tile_edge,
            context.selection.parameters.decode_overlap,
        )?;
    }
    mlx_gen::request_scope::admit(gen_core::standard_memory_strategy_safety_check(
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

struct ActiveSvdEvidence {
    expected: String,
    armed: bool,
}

impl ActiveSvdEvidence {
    fn new(expected: String) -> Self {
        Self {
            expected,
            armed: false,
        }
    }

    fn arm(&mut self) -> gen_core::Result<()> {
        ACTIVE_EVIDENCE.with(|active| {
            let mut slot = active.borrow_mut();
            if self.armed {
                return if slot.as_deref() == Some(self.expected.as_str()) {
                    Ok(())
                } else {
                    Err(gen_core::Error::Unsupported(format!(
                        "{}: SVD request evidence on this thread changed unexpectedly",
                        crate::MODEL_ID
                    )))
                };
            }
            if slot.is_some() {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: another SVD request is active on this thread",
                    crate::MODEL_ID
                )));
            }
            *slot = Some(self.expected.clone());
            self.armed = true;
            Ok(())
        })
    }

    fn disarm(&mut self) {
        if self.armed {
            ACTIVE_EVIDENCE.with(|active| *active.borrow_mut() = None);
            self.armed = false;
        }
    }
}

impl Drop for ActiveSvdEvidence {
    fn drop(&mut self) {
        self.disarm();
    }
}

pub(crate) fn svd_component_lifetimes() -> gen_core::Result<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &crate::model::route_svd().structure.residency,
    ))
}

pub fn prepare_execution<'a>(
    prepared: &'a PreparedSvdMemory,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'a>>> {
    validate_context(prepared, context)?;
    let lifetimes = svd_component_lifetimes()?;
    let plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
        crate::MODEL_ID,
        &prepared.contract,
        context,
    )?
    .with_default_frames(context.geometry.frames)
    .with_component_lifetimes(Some(lifetimes));
    let active_guard = Rc::new(RefCell::new(ActiveSvdEvidence::new(
        context.evidence_revision.clone(),
    )));
    let apply_guard = Rc::clone(&active_guard);
    let prepared_apply = prepared.clone();
    let expected_revision = context.evidence_revision.clone();
    Ok(Some(plan.into_handle_with_hooks(
        move |_execution, request| {
            let actual = request_evidence_revision(&prepared_apply, request)?;
            if actual != expected_revision {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: request axes crossed after admission",
                    crate::MODEL_ID
                )));
            }
            apply_guard.borrow_mut().arm()
        },
        move |_outcome| {
            active_guard.borrow_mut().disarm();
            mlx_gen::request_scope::mlx_device_cleanup()
        },
    )))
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
        mlx_gen::request_scope::validate_r2_decode_domain(
            crate::MODEL_ID,
            &mlx_gen::codecs::SVD_TILING_LAW,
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
    let expected = crate::model::route_svd().weights_free_memory_contract(spec)?;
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
        evidence_revision: "svd-mlx-structural-estimate".to_owned(),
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
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    let lifetimes = svd_component_lifetimes()?;
    let default_frames = context.geometry.frames;
    mlx_gen::request_scope::prepare_mlx_execution(
        MemorySafetyDecision::Accept,
        crate::MODEL_ID,
        contract,
        context,
        move |plan| {
            Ok(plan
                .with_default_frames(default_frames)
                .with_component_lifetimes(Some(lifetimes)))
        },
    )
}

fn registered_prepare_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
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
    validate_context(&prepared, context)?;
    let lifetimes = svd_component_lifetimes()?;
    let default_frames = context.geometry.frames;
    let plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
        crate::MODEL_ID,
        &prepared.contract,
        context,
    )?
    .with_default_frames(default_frames)
    .with_component_lifetimes(Some(lifetimes));
    let active_guard = Rc::new(RefCell::new(ActiveSvdEvidence::new(
        context.evidence_revision.clone(),
    )));
    let apply_guard = Rc::clone(&active_guard);
    let expected_revision = context.evidence_revision.clone();
    Ok(Some(plan.into_handle_with_hooks(
        move |_execution, request| {
            let actual = request_evidence_revision(&prepared, request)?;
            if actual != expected_revision {
                return Err(gen_core::Error::Unsupported(format!(
                    "{}: request axes crossed after admission",
                    crate::MODEL_ID
                )));
            }
            apply_guard.borrow_mut().arm()
        },
        move |_outcome| {
            active_guard.borrow_mut().disarm();
            mlx_gen::request_scope::mlx_device_cleanup()
        },
    )))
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
    use mlx_gen::gen_core::{Conditioning, Image, MemoryStrategySupport, OffloadPolicy};

    /// AC (SC-22662): the SVD-XT contract publishes the axes of the conv U-Net and the temporal
    /// decoder this crate declares, and passes the shared facts conformance check.
    ///
    /// The two axes a conv U-Net cannot express stay absent rather than being fabricated, while
    /// `vae_temporal_scale` is a real `Some(1)`: one latent unit is one output frame.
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
            extensions: mlx_gen::gen_core::FamilyExtensions {
                svd: Some(mlx_gen::gen_core::SvdExtension {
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
        assert_eq!(layout.domain, gen_core::MemoryBudgetDomain::UnifiedMemory);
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
        assert_eq!(phase.decoded_tensor_bytes, 5 * rgb_frame * 4);
        assert_eq!(layout.output_conversion.device_bytes, 5 * rgb_frame * 17);
        assert_eq!(layout.output_conversion.host_bytes, 0);
        assert_eq!(
            plan.minimum_decode_live_bytes(gen_core::MemoryBudgetDomain::UnifiedMemory)
                .unwrap(),
            18 + 5 * rgb_frame * 18,
        );
        assert_eq!(
            plan.minimum_decode_live_bytes(gen_core::MemoryBudgetDomain::HostRam)
                .unwrap(),
            0
        );
        assert_eq!(phase.latent_bytes, 5 * 32 * 40 * 4 * 4);
        let embed = 1024 * 4;
        let ids = 3 * 4;
        let guidance = 5 * 4;
        assert_eq!(
            phase.retained_bytes,
            phase.latent_bytes / 5
                + embed
                + ids
                + 2 * (phase.latent_bytes + embed + ids)
                + guidance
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
            2 * 25 * rgb_frame * 4
        );
        assert_eq!(
            other.layout().output_conversion.device_bytes,
            25 * rgb_frame * 17
        );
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
    fn architecture_facts_follow_the_static_unet_and_vae_defaults() {
        let route = crate::model::route_svd();
        assert!(
            !route.derive_memory_contract_surfaces().unwrap().is_empty(),
            "SVD route exposes D+S (StagedResidency + BoundedDecode) surfaces"
        );
        for surface in route.memory_contract_surface_specs().unwrap() {
            let contract = weights_free_resident_contract(&surface.spec).unwrap();
            assert_eq!(
                contract
                    .capability(MemoryStrategy::BoundedDecode)
                    .unwrap()
                    .support,
                MemoryStrategySupport::Implemented
            );
            assert_eq!(
                contract.architecture_facts,
                mlx_gen::gen_core::MemoryArchitectureFacts {
                    attention_heads: None,
                    // 320/5 = 640/10 = 1280/20 = 64, uniform across all four resolutions.
                    head_dim: Some(64),
                    transformer_blocks: None,
                    patch_size: None,
                    latent_channels: Some(4),
                    vae_spatial_scale: Some(8),
                    vae_temporal_scale: Some(1),
                    activation_dtype_width: Some(2),
                    attention_score_budget_elements: None,
                },
                "{} architecture facts",
                surface.selector.id()
            );
            assert!(contract.architecture_facts.has_declared_architecture_axis());
            gen_core_testkit::assert_memory_contract_facts_conform(&contract);
        }
        // The published spatial scale IS the compression the latent allocation divides by.
        assert_eq!(
            architecture_facts().vae_spatial_scale,
            Some(crate::VAE_SCALE)
        );
    }

    /// A U-Net whose resolutions disagree on head width has none to publish.
    #[test]
    fn a_non_uniform_head_width_declines_the_axis() {
        let unet = crate::config::UnetConfig {
            num_attention_heads: vec![5, 10, 20, 21],
            ..Default::default()
        };
        assert_eq!(uniform_head_dim(&unet), None);

        // A head-count vector shorter than the resolution list declines rather than zipping: the
        // surviving prefix is uniform, so a `zip` would publish a width on the strength of
        // resolutions it never examined.
        let mut short = crate::config::UnetConfig::default();
        short
            .num_attention_heads
            .truncate(short.block_out_channels.len() - 1);
        assert!(!short.num_attention_heads.is_empty());
        assert_eq!(
            uniform_head_dim(&short),
            None,
            "a truncated head list is not a uniform stack"
        );

        // And the mirror case: more head counts than resolutions.
        let mut long = crate::config::UnetConfig::default();
        long.num_attention_heads
            .push(*long.num_attention_heads.last().unwrap());
        assert_eq!(
            uniform_head_dim(&long),
            None,
            "an over-long head list is not a uniform stack"
        );
    }

    fn write_safetensors(path: &Path, tensors: &[(&str, &str, &[usize])]) {
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut offset = 0_u64;
        let mut header = serde_json::Map::new();
        let mut data = Vec::new();
        for &(name, dtype, shape) in tensors {
            let width = match dtype {
                "F32" => 4,
                "F16" => 2,
                "F8_E4M3" | "U8" => 1,
                _ => panic!("dtype"),
            };
            let bytes = shape.iter().product::<usize>() * width;
            header.insert(
                name.to_owned(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, offset + bytes as u64],
                }),
            );
            data.resize(data.len() + bytes, name.len() as u8);
            offset += bytes as u64;
        }
        let mut json = serde_json::to_vec(&header).unwrap();
        while !json.len().is_multiple_of(8) {
            json.push(b' ');
        }
        let mut bytes = (json.len() as u64).to_le_bytes().to_vec();
        bytes.extend(json);
        bytes.extend(data);
        std::fs::write(path, bytes).unwrap();
    }

    fn fixture() -> (tempfile::TempDir, LoadSpec) {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp
            .path()
            .join("models--stabilityai--stable-video-diffusion-img2vid-xt")
            .join("snapshots")
            .join("0123456789abcdef0123456789abcdef01234567");
        for relative in EXPECTED_TENSOR_INVENTORY {
            let dtype = if relative.contains("fp16") {
                "F16"
            } else {
                "F32"
            };
            let shape: &[usize] = if relative.starts_with("image_encoder") {
                &[2, 3]
            } else if relative.starts_with("unet") {
                &[3, 5]
            } else {
                &[5, 7]
            };
            write_safetensors(&root.join(relative), &[("weight", dtype, shape)]);
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(root))
            .with_resolved_route(crate::MODEL_ID)
            .with_offload_policy(OffloadPolicy::Resident);
        prepare_load_spec(&mut spec).unwrap();
        (tmp, spec)
    }

    #[test]
    fn physical_facts_are_mixed_f16_f32_and_expose_staged_and_bounded_decode() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        assert_eq!(prepared.contract.asset_facts.conditioning_bytes, 12);
        assert_eq!(prepared.contract.asset_facts.transformer_bytes, 30);
        assert_eq!(prepared.contract.asset_facts.decoder_bytes, 140);
        assert_eq!(prepared.contract.asset_facts.base_bytes, 182);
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
    fn complete_local_override_gets_a_path_and_content_bound_identity() {
        let (_tmp, canonical) = fixture();
        let source = match &canonical.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        let local = tempfile::tempdir().unwrap();
        for relative in EXPECTED_TENSOR_INVENTORY {
            let destination = local.path().join(relative);
            std::fs::create_dir_all(destination.parent().unwrap()).unwrap();
            std::fs::copy(source.join(relative), destination).unwrap();
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(local.path().to_path_buf()))
            .with_resolved_route(crate::MODEL_ID)
            .with_offload_policy(OffloadPolicy::Resident);
        prepare_load_spec(&mut spec).unwrap();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        assert!(prepared.revision.starts_with("local:"));
        assert_eq!(prepared.numeric_tier().precision, Precision::Bf16);

        let selected = local.path().join(SELECTED_FILES[0].0);
        let mut bytes = std::fs::read(&selected).unwrap();
        *bytes.last_mut().unwrap() ^= 1;
        std::fs::write(selected, bytes).unwrap();
        assert!(prepared.ensure_unchanged().is_err());
    }

    #[test]
    fn prepared_component_admits_encoded_rows_and_refuses_unowned_integer_planes() {
        let (_tmp, original) = fixture();
        let WeightsSource::Dir(root) = &original.weights else {
            unreachable!()
        };
        let file = root.join(SELECTED_FILES[0].0);
        let fresh = || {
            LoadSpec::new(original.weights.clone())
                .with_resolved_route(crate::MODEL_ID)
                .with_offload_policy(OffloadPolicy::Resident)
        };
        write_safetensors(&file, &[("p.weight", "F8_E4M3", &[2, 3])]);
        let mut spec = fresh();
        prepare_load_spec(&mut spec).unwrap();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let expected = if mlx_gen::metal_available() { 6 } else { 12 };
        assert_eq!(prepared.contract.asset_facts.conditioning_bytes, expected);
        prepared.ensure_unchanged().unwrap();
        write_safetensors(
            &file,
            &[("p.weight", "F8_E4M3", &[2, 3]), ("unknown", "U8", &[1])],
        );
        let mut spec = fresh();
        prepare_load_spec(&mut spec).unwrap();
        assert!(PreparedSvdMemory::prepare(&spec).is_err());
    }

    #[test]
    fn same_length_mutation_and_inventory_drift_fail_closed() {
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
        write_safetensors(&root.join("unet/extra.safetensors"), &[("x", "F32", &[1])]);
        assert!(PreparedSvdMemory::prepare(&spec).is_err());
    }

    #[test]
    fn crossed_repository_revision_and_overlay_refuse() {
        let (_tmp, mut spec) = fixture();
        spec.adapters.push(gen_core::AdapterSpec::new(
            PathBuf::from("adapter.safetensors"),
            1.0,
            gen_core::AdapterKind::Lora,
        ));
        assert!(PreparedSvdMemory::prepare(&spec).is_err());
        let tmp = tempfile::tempdir().unwrap();
        let mut crossed = spec.clone();
        crossed.weights = WeightsSource::Dir(
            tmp.path()
                .join("other/snapshots/0123456789abcdef0123456789abcdef01234567"),
        );
        assert!(PreparedSvdMemory::prepare(&crossed).is_err());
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
                    width: 320,
                    height: 240,
                    pixels: vec![7; 320 * 240 * 3],
                },
                strength: None,
            }],
            frames: Some(25),
            fps: Some(7),
            video_mode: Some("image_to_video".into()),
            extensions: mlx_gen::gen_core::FamilyExtensions {
                svd: Some(mlx_gen::gen_core::SvdExtension {
                    motion_bucket_id: Some(127.0),
                    noise_aug_strength: Some(0.02),
                    decode_chunk_size: Some(8),
                    conditioning_fps: Some(7),
                }),
                ..Default::default()
            },
            ..Default::default()
        }
    }

    #[test]
    fn exact_request_identity_binds_source_shape_content_and_schedule() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let baseline = request_evidence_revision(&prepared, &request()).unwrap();
        let mut crossed = request();
        crossed.seed = Some(18);
        assert_ne!(
            baseline,
            request_evidence_revision(&prepared, &crossed).unwrap()
        );
        let mut crossed = request();
        if let Conditioning::Reference { image, .. } = &mut crossed.conditioning[0] {
            image.pixels[0] ^= 1;
        }
        assert_ne!(
            baseline,
            request_evidence_revision(&prepared, &crossed).unwrap()
        );
        let mut invalid = request();
        invalid.conditioning.push(invalid.conditioning[0].clone());
        assert!(validate_memory_request(&invalid).is_err());
        let mut invalid = request();
        invalid.sampler = Some("not-a-sampler".into());
        assert!(validate_memory_request(&invalid).is_err());
        let mut invalid = request();
        if let Conditioning::Reference { image, .. } = &mut invalid.conditioning[0] {
            image.pixels.pop();
        }
        assert!(validate_memory_request(&invalid).is_err());
        let mut invalid = request();
        if let Conditioning::Reference { image, .. } = &mut invalid.conditioning[0] {
            image.width = crate::model::MAX_REFERENCE_DIM + 1;
        }
        assert!(validate_memory_request(&invalid).is_err());
    }

    #[test]
    fn prepare_execution_arms_clears_tls_and_rejects_second_handle_until_finish() {
        let (_tmp, spec) = fixture();
        let prepared = PreparedSvdMemory::prepare(&spec).unwrap();
        let mut req = request();
        let revision = request_evidence_revision(&prepared, &req).unwrap();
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
            overlay: None,
            budget: gen_core::MemoryBudget {
                total_bytes: 8192,
                committed_bytes: 512,
                reclaimable_bytes: 128,
                reserved_headroom_bytes: 256,
            },
            predicted_peak_bytes: 2048,
            cache_state: gen_core::MemoryCacheState::Cold,
            evidence_revision: revision,
            low_res_start: None,
        };
        assert!(ACTIVE_EVIDENCE.with(|slot| slot.borrow().is_none()));
        let mut handle = prepare_execution(&prepared, &context).unwrap().unwrap();
        let mut crossed = req.clone();
        crossed.seed = Some(999);
        assert!(handle.apply_to_request(&mut crossed).is_err());
        assert!(ACTIVE_EVIDENCE.with(|slot| slot.borrow().is_none()));

        handle.apply_to_request(&mut req).unwrap();
        crossed.memory = Some(gen_core::GenerationMemory::default());
        assert!(validate_active_request(&prepared, &crossed).is_err());
        // Idempotent reapply on the same handle succeeds.
        handle.apply_to_request(&mut req).unwrap();
        let mut second = prepare_execution(&prepared, &context).unwrap().unwrap();
        assert!(second.apply_to_request(&mut req.clone()).is_err());
        drop(second);

        handle.finish(MemoryRunOutcome::Complete).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|slot| slot.borrow().is_none()));

        context.geometry.frames = 25;
        let mut req_drop = request();
        let mut drop_handle = prepare_execution(&prepared, &context).unwrap().unwrap();
        drop_handle.apply_to_request(&mut req_drop).unwrap();
        assert!(ACTIVE_EVIDENCE.with(|slot| slot.borrow().is_some()));
        drop(drop_handle);
        assert!(ACTIVE_EVIDENCE.with(|slot| slot.borrow().is_none()));
    }
}
