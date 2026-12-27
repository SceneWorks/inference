//! Exact Resident-only memory contract for the public SCAIL-2 character-animation route.

use std::cell::RefCell;
use std::path::{Path, PathBuf};
use std::rc::Rc;
use std::sync::{Arc, Mutex};

use mlx_gen::gen_core::{
    self, AdapterKind, ComponentLifetimes, GenerationRequest, LoadShape, LoadSpec,
    MemoryAssetFacts, MemoryCalibrationIdentity, MemoryFormulaVariable, MemoryNumericTier,
    MemoryPhase, MemoryProviderContract, MemoryRunContext, MemoryRunHandle, MemorySafetyDecision,
    MemoryStrategy, MemoryStrategySupport, MemoryStructuralResidentEvidence, Precision, Quant,
    ResidentRequestMemory, RouteAttentionMemorySpec, RouteBlockStackMemorySpec,
    RouteCalibrationSource, RouteCalibrationSpec, RouteCodecMemorySpec, RouteControlOverlayRule,
    RouteFormulaEnvelopeMode, RouteMemoryArchitectureSpec, RouteMemoryBackendSpec,
    RouteMemoryContractSpec, RouteMemoryDerivationMode, RouteMemoryFormulaSpec,
    RouteMemoryLoadRules, RouteMemoryRuntimeFacts, RouteMemorySurfaceUniverse, RouteOverlayDirRule,
    RouteStagedResidencyMode, RouteStaticArchitectureFacts, RouteSynchronizedPhaseRelease,
    WeightsSource, MEMORY_STRUCTURAL_RESIDENT_EVIDENCE_ABI,
};
use sha2::{Digest, Sha256};

pub const PROVIDER_ID: &str = crate::pipeline::MODEL_ID;
pub const CANONICAL_REPOSITORY: &str = "SceneWorks/scail2-mlx";
pub const CANONICAL_REVISION: &str = "ce88cfdb1008f395e9c820e525e6db7b6695f7b3";
pub const PUBLIC_BUCKETS: &[(u32, u32)] = &[(832, 480), (480, 832), (1280, 704), (704, 1280)];
pub const PUBLIC_FRAMES: &[u32] = &[45, 61, 77];
/// Domain separator for the provider-side animation-carrier content digest.
const CARRIER_DIGEST_DOMAIN: &str = "scail2-mlx-carrier-v1";

/// Backend token folded into every production calibration string minted here (sc-22736).
///
/// `SceneWorks/scail2-mlx` is a **backend-shared** repository: the candle provider opens the same
/// snapshot bytes under the same provider id `scail2_14b`. Two lanes with two different resident
/// realizations must never mint the same identity, so the backend is a key of the table, not a
/// comment on it.
const CALIBRATION_BACKEND: &str = "mlx";

/// Backend token folded into the hashed pre-image of the structural Resident receipt (sc-22736).
///
/// Deliberately *not* [`CALIBRATION_BACKEND`]: this names the realization
/// ([`MemoryBackendRealization::MlxMetal`]) rather than the crate family, and the two strings are
/// consumed by different seams. Before this token existed both providers hashed
/// `repository ‖ revision ‖ tier-dir ‖ pins ‖ adapters` and therefore minted an **identical**
/// `receipt_sha256` for the same `bf16` root, so an `evidence_revision` issued by one lane parsed
/// clean against the other lane's sealed receipt.
const STRUCTURAL_EVIDENCE_BACKEND: &str = "mlx-metal";

/// Eager captures keep their retained identity; deferred loads publish their own composition.
fn calibration_load_composition(shape: LoadShape) -> &'static str {
    match shape {
        LoadShape::EagerMaterialization => "resident-eager",
        LoadShape::DeferredMaterialization => "deferred",
    }
}

/// Isolated identity of the weights-free registry-conformance surface (sc-22736).
///
/// A `…-weights-free-conformance-v1` namespace, deliberately disjoint from every string
/// [`production_calibration_fingerprint`] can mint: the witness has no artifact, no pins and
/// [`MemoryAssetFacts::default`] bytes, so a memory anchor must never be able to bind to it by
/// replaying a production handshake against the catalog surface.
pub const WEIGHTS_FREE_CONFORMANCE_FINGERPRINT: &str = "scail2-14b-mlx-weights-free-conformance-v1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum AdapterRealization {
    Residual,
    FoldedFullRank,
    Hybrid,
}

#[derive(Clone, Debug)]
pub(crate) struct AdapterReceipt {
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
    resident_bytes: u64,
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
        // SCAIL-2 is a single-pass, single-expert DiT. Recording a target is insufficient when the
        // loader cannot execute it; refuse instead of silently widening it to the whole model.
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
        // The seal's acquisition-time content digest: hashed once per file identity, not re-read.
        let digest =
            mlx_gen::gen_core::snapshot_inventory::hex_lower(&pin.content_or_identity_digest());
        let (realization, physical_bytes, resident_bytes, transient_bytes) =
            pin.read_unchanged(|path| {
                let headers = gen_core::weightsmeta::safetensors_path_tensor_headers(path)?;
                if headers.is_empty() {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{PROVIDER_ID}: adapter {ordinal} contains no tensors"
                    )));
                }
                let mut folded = 0_u64;
                let mut residual = 0_u64;
                for tensor in headers {
                    if tensor.name.ends_with(".diff") || tensor.name.ends_with(".diff_b") {
                        folded = folded.checked_add(tensor.data_bytes).ok_or_else(|| {
                            gen_core::Error::Msg(format!("{PROVIDER_ID}: adapter byte overflow"))
                        })?;
                    } else {
                        residual = residual.checked_add(tensor.data_bytes).ok_or_else(|| {
                            gen_core::Error::Msg(format!("{PROVIDER_ID}: adapter byte overflow"))
                        })?;
                    }
                }
                let physical = folded.checked_add(residual).ok_or_else(|| {
                    gen_core::Error::Msg(format!("{PROVIDER_ID}: adapter byte overflow"))
                })?;
                if physical == 0 {
                    return Err(gen_core::Error::Unsupported(format!(
                        "{PROVIDER_ID}: adapter {ordinal} contains no realized tensor bytes"
                    )));
                }
                let realization = match (folded > 0, residual > 0) {
                    (false, true) => AdapterRealization::Residual,
                    (true, false) => AdapterRealization::FoldedFullRank,
                    (true, true) => AdapterRealization::Hybrid,
                    (false, false) => unreachable!("nonempty headers carry bytes"),
                };
                Ok::<_, gen_core::Error>((realization, physical, residual, folded))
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
            resident_bytes,
            transient_bytes,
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
            || self.resident_bytes.saturating_add(self.transient_bytes) != self.physical_bytes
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
    tier: QuantTier,
    canonical: bool,
    facts: MemoryAssetFacts,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum QuantTier {
    Bf16,
    Q8,
    Q4,
}

impl QuantTier {
    fn quant(self) -> Option<Quant> {
        match self {
            Self::Bf16 => None,
            Self::Q8 => Some(Quant::Q8),
            Self::Q4 => Some(Quant::Q4),
        }
    }

    fn directory(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::Q4 => "q4",
        }
    }
}

impl ArtifactReceipt {
    fn capture(spec: &LoadSpec, adapters: &[AdapterReceipt]) -> gen_core::Result<Self> {
        let WeightsSource::Dir(root) = &spec.weights else {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: requires directory weights"
            )));
        };
        let lexical_root = std::path::absolute(root)?;
        let root = std::fs::canonicalize(root)?;
        let config = crate::config::Scail2Config::from_model_dir(&root)
            .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
        let tier = match config.wan.quantization.as_ref().map(|quant| quant.bits) {
            None => QuantTier::Bf16,
            Some(8) => QuantTier::Q8,
            Some(4) => QuantTier::Q4,
            other => {
                return Err(gen_core::Error::Unsupported(format!(
                    "{PROVIDER_ID}: unsupported on-disk quantization {other:?}"
                )))
            }
        };
        // Canonical tiers are already packed (or dense bf16). `quantize` would be an independent
        // on-load transform and must remain unset; the selected/loaded tier is bound by the exact
        // directory plus config/tensor receipt instead.
        if spec.quantize.is_some() {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: canonical tier loads must not request a second on-load quantization"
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
                total.checked_add(tensor.data_bytes).ok_or_else(|| {
                    gen_core::Error::Msg(format!("{PROVIDER_ID}: component byte overflow"))
                })
            })
        };
        let conditioning_bytes = component_bytes("t5_encoder.safetensors")?
            .checked_add(component_bytes("clip.safetensors")?)
            .ok_or_else(|| {
                gen_core::Error::Msg(format!("{PROVIDER_ID}: conditioning byte overflow"))
            })?;
        let transformer_bytes = component_bytes("dit.safetensors")?;
        let decoder_bytes = component_bytes("vae.safetensors")?;
        let overlay_bytes = adapters.iter().try_fold(0_u64, |total, receipt| {
            total.checked_add(receipt.resident_bytes).ok_or_else(|| {
                gen_core::Error::Msg(format!("{PROVIDER_ID}: overlay byte overflow"))
            })
        })?;
        let base_bytes = conditioning_bytes
            .checked_add(transformer_bytes)
            .and_then(|value| value.checked_add(decoder_bytes))
            .ok_or_else(|| gen_core::Error::Msg(format!("{PROVIDER_ID}: base byte overflow")))?;
        let canonical = canonical_artifact_path(&root, tier)
            && spec.resolved_route.as_deref() == Some(PROVIDER_ID);
        let receipt = Self {
            root,
            pins,
            tier,
            canonical,
            facts: MemoryAssetFacts {
                base_bytes,
                conditioning_bytes,
                transformer_bytes,
                decoder_bytes,
                overlay_bytes,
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

fn canonical_artifact_path(root: &Path, tier: QuantTier) -> bool {
    root.file_name().and_then(|name| name.to_str()) == Some(tier.directory())
        && root.components().any(|part| {
            matches!(
                part.as_os_str().to_str(),
                Some("models--SceneWorks--scail2-mlx") | Some("SceneWorks__scail2-mlx")
            )
        })
        && root
            .components()
            .any(|part| part.as_os_str().to_str() == Some(CANONICAL_REVISION))
}

/// Production calibration identity table of the shipped SCAIL-2 cells, keyed on
/// (proven artifact tier, backend) (sc-22736, epic sc-22723 E1/E4).
///
/// This is the TABLE, not the binding: only `production_calibration_identity`, which proves the
/// tier against the artifact on disk first, may turn one of these strings into a contract identity.
///
/// The SceneWorks manifest ships one `SceneWorks/scail2-mlx` repository with the `bf16`, `q8` and
/// `q4` variants, and both engine lanes load all three. Until sc-22736 `build_contract` wrote
/// `calibration: None` on every path, so all six `<tier>:<backend>` cells published nothing and a
/// memory anchor had nothing to bind: the SceneWorks capture arm reads `contract.calibration` off
/// the LOADED generator and refuses a contract without one.
///
/// The tier is a key because three tiers are three different resident sets and one anchor cannot
/// price all three. The backend is a key because this repository is backend-shared —
/// `candle-gen-scail2` opens the same bytes under the same provider id — and the two lanes hold
/// those bytes in different realizations. The eager identity is retained byte-for-byte; deferred
/// materialization has a distinct fingerprint as well as a distinct typed load shape.
///
/// `artifact_tier` is the tier of the DiT **on disk**, never [`LoadSpec::quantize`], so a tier this
/// family does not ship is unnameable rather than collapsed onto a neighbour.
pub fn production_calibration_fingerprint(artifact_tier: Option<Quant>) -> Option<String> {
    calibration_fingerprint(
        FINGERPRINT_PROFILE.fingerprint?,
        artifact_tier,
        LoadShape::EagerMaterialization,
    )
}

fn calibration_fingerprint(
    table: gen_core::MemoryFingerprintTable,
    artifact_tier: Option<Quant>,
    load_shape: LoadShape,
) -> Option<String> {
    let tier = Quant::affine_tier_label(artifact_tier)?;
    Some(table.render(
        &format!(
            "{CALIBRATION_BACKEND}-{}",
            calibration_load_composition(load_shape)
        ),
        tier,
    ))
}

/// The SCAIL-2 fingerprint spelling (sc-27307). The family serves one route, so the table's route
/// slot carries the realization coordinate (`{backend}-{load composition}`) the string is keyed on.
/// The safety check stays provider-owned: it re-verifies the prepared artifact receipt and the
/// prepared context identity, state a contract-and-context profile gate does not hold.
const FINGERPRINT_PROFILE: gen_core::ProviderMemoryProfile = gen_core::ProviderMemoryProfile {
    fingerprint: Some(gen_core::MemoryFingerprintTable {
        template: "scail2-14b-{tier}-{route}-v1",
        routes: &[],
        pins: &[],
    }),
    ..gen_core::ProviderMemoryProfile::STANDARD
};

/// Proves, from the artifact on disk alone, which shipped SCAIL-2 tier `spec` opens.
///
/// Two independent readings must agree before a tier is proven: the `quantization.bits` marker the
/// converter wrote into the snapshot's own `config.json` — the very call
/// [`ArtifactReceipt::capture`] and the DiT loader make — and the canonical
/// `models--SceneWorks--scail2-mlx/…/<revision>/<tier>` path that
/// [`canonical_artifact_path`] pins. A snapshot that is not the canonical artifact is `Ok(None)`:
/// admissible perhaps, but not a cell of the shipped table.
///
/// Errors are for the *artifact*, not for the caller: an unreadable or unparseable `config.json`,
/// or a bit width this family never shipped, is an `Err` here so a caller that wants the hard
/// failure can have it, while [`production_calibration_identity`] turns it into a withheld
/// identity with `.ok()?` rather than failing the load.
fn proven_artifact_tier(spec: &LoadSpec) -> gen_core::Result<Option<QuantTier>> {
    let WeightsSource::Dir(root) = &spec.weights else {
        return Ok(None);
    };
    let root = std::fs::canonicalize(root)?;
    let config = crate::config::Scail2Config::from_model_dir(&root)
        .map_err(|error| gen_core::Error::Msg(error.to_string()))?;
    let tier = match config.wan.quantization.as_ref().map(|quant| quant.bits) {
        None => QuantTier::Bf16,
        Some(8) => QuantTier::Q8,
        Some(4) => QuantTier::Q4,
        other => {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: unsupported on-disk quantization {other:?}"
            )))
        }
    };
    Ok(canonical_artifact_path(&root, tier).then_some(tier))
}

/// The identity a loaded SCAIL-2 cell publishes, bound to the artifact it opens (sc-22736).
///
/// This is the BINDING; the production fingerprint table names the actual load shape. Two gates,
/// both fail-closed:
///
/// * `spec.quantize` must be unset. On this engine the tier is the *directory*: every canonical
///   tier is already packed (or dense bf16), so a `quantize` knob would be an independent on-load
///   transform whose peak no anchor measured. [`ArtifactReceipt::capture`] refuses it outright on
///   the production path; the identity withholds independently so the two cannot drift apart.
///   Since sc-22736 [`validate_load_spec`] admits it, because a weights-free surface SELECTOR
///   carries its tier in `quantize` and never opens an artifact — the production refusal is the
///   one that binds.
/// * the load must carry no adapter. An overlay is a different resident set — `overlay_bytes` and
///   the folded-full-rank transient both move — and the clean base cell is the one the anchor
///   prices.
///
/// Withholding is never fatal. [`proven_artifact_tier`] returns a `Result`, and `.ok()?` turns an
/// unreadable or self-inconsistent artifact into *no identity* rather than a refused load — the
/// contract read still succeeds, which is what keeps a publishable snapshot loadable.
fn production_calibration_identity(
    spec: &LoadSpec,
    adapters_present: bool,
) -> Option<MemoryCalibrationIdentity> {
    if spec.quantize.is_some() || adapters_present {
        return None;
    }
    let tier = proven_artifact_tier(spec).ok().flatten()?;
    calibration_fingerprint(
        FINGERPRINT_PROFILE.fingerprint?,
        tier.quant(),
        spec.load_shape,
    )
    .map(|fingerprint| MemoryCalibrationIdentity::new(fingerprint, spec.load_shape))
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
    fn capture_verified_artifacts(
        spec: &LoadSpec,
    ) -> gen_core::Result<(Vec<AdapterReceipt>, ArtifactReceipt, MemoryNumericTier)> {
        validate_load_spec(spec)?;
        spec.validate_prepared_file_pins()?;
        let adapters = spec
            .adapters
            .iter()
            .enumerate()
            .map(|(ordinal, adapter)| AdapterReceipt::capture(spec, ordinal, adapter))
            .collect::<gen_core::Result<Vec<_>>>()?;
        let artifact = ArtifactReceipt::capture(spec, &adapters)?;
        let tier = MemoryNumericTier {
            precision: Precision::Bf16,
            quant: artifact.tier.quant(),
            component_precision_floors: &[],
        };
        if !artifact.canonical {
            return Err(gen_core::Error::Unsupported(format!(
                "{PROVIDER_ID}: weights must be the canonical {CANONICAL_REPOSITORY}@{CANONICAL_REVISION}/{} artifact",
                artifact.tier.directory()
            )));
        }
        Ok((adapters, artifact, tier))
    }

    fn runtime_facts_from_parts(
        spec: &LoadSpec,
        artifact: &ArtifactReceipt,
        adapters_present: bool,
    ) -> RouteMemoryRuntimeFacts {
        RouteMemoryRuntimeFacts {
            asset_facts: artifact.facts,
            resident_components: Vec::new(),
            replace_resident_components: false,
            include_overlay_variable: None,
            calibration_override: Some(production_calibration_identity(spec, adapters_present)),
            streamable_override: None,
            phase_facts_override: None,
            architecture_facts_override: Some(architecture_facts(spec)),
            resolved_quant_override: None,
        }
    }

    pub(crate) fn prepare(spec: &LoadSpec) -> gen_core::Result<Self> {
        let (adapters, artifact, tier) = Self::capture_verified_artifacts(spec)?;
        let runtime = Self::runtime_facts_from_parts(spec, &artifact, !adapters.is_empty());
        let contract = crate::pipeline::route_scail2().derive_memory_contract_with_overrides(
            spec,
            RouteMemoryDerivationMode::Production,
            runtime,
        )?;
        let structural_evidence =
            build_structural_evidence(&artifact, &adapters, tier, spec.load_shape);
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
/// color mask, and every driving frame/mask pair, each bound by geometry **and** pixel content.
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
/// caller. The carrier digest comes from the request's own bytes, never from the revision being
/// checked.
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
/// `active_context` was armed and cleared but never read.
pub(crate) fn validate_active_request(
    memory: &PreparedMemory,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    if request.memory.is_none() {
        return Ok(());
    }
    let active = memory.active_context.lock().expect("SCAIL active context");
    let Some(context) = active.as_ref() else {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: memory-managed generation requires an admitted memory scope"
        )));
    };
    validate_request_identity(memory, context, request)
}

struct ActiveScail2Context {
    slot: Arc<Mutex<Option<MemoryRunContext>>>,
    context: MemoryRunContext,
    armed: bool,
}

impl ActiveScail2Context {
    fn new(slot: Arc<Mutex<Option<MemoryRunContext>>>, context: MemoryRunContext) -> Self {
        Self {
            slot,
            context,
            armed: false,
        }
    }

    fn arm(&mut self) {
        if !self.armed {
            *self.slot.lock().expect("SCAIL active context") = Some(self.context.clone());
            self.armed = true;
        }
    }

    fn disarm(&mut self) {
        if self.armed {
            *self.slot.lock().expect("SCAIL active context") = None;
            self.armed = false;
        }
    }
}

impl Drop for ActiveScail2Context {
    fn drop(&mut self) {
        self.disarm();
    }
}

fn validate_structural_request_identity(
    structural_evidence: &MemoryStructuralResidentEvidence,
    context: &MemoryRunContext,
    request: &GenerationRequest,
) -> gen_core::Result<()> {
    validate_context_revision_shape(structural_evidence, context)?;
    let actual = request_evidence_revision(structural_evidence, request, context.selection)?;
    if actual != context.evidence_revision {
        return Err(gen_core::Error::Unsupported(format!(
            "{PROVIDER_ID}: actual generation request crossed its admitted identity"
        )));
    }
    Ok(())
}

fn build_structural_evidence(
    artifact: &ArtifactReceipt,
    adapters: &[AdapterReceipt],
    tier: MemoryNumericTier,
    load_shape: LoadShape,
) -> MemoryStructuralResidentEvidence {
    build_structural_evidence_in_backend(
        artifact,
        adapters,
        tier,
        load_shape,
        STRUCTURAL_EVIDENCE_BACKEND,
    )
}

/// [`build_structural_evidence`] with the backend token passed in, so a test can prove the token is
/// a hashed input by minting the sibling lane's receipt for the same root and comparing digests.
///
/// Every other field of the receipt — `provider_id`, `repository`, `revision`, `variant` — is
/// identical across the two lanes by construction (one backend-shared repository, one provider id),
/// so `receipt_sha256` is the only place the backend can be recorded.
fn build_structural_evidence_in_backend(
    artifact: &ArtifactReceipt,
    adapters: &[AdapterReceipt],
    tier: MemoryNumericTier,
    load_shape: LoadShape,
    backend: &str,
) -> MemoryStructuralResidentEvidence {
    let mut hasher = Sha256::new();
    hasher.update(CANONICAL_REPOSITORY);
    hasher.update(CANONICAL_REVISION);
    hasher.update(backend);
    hasher.update(artifact.tier.directory());
    // Preserve the existing eager receipt while binding deferred materialization distinctly.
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
        hasher.update(adapter.resident_bytes.to_le_bytes());
        hasher.update(adapter.transient_bytes.to_le_bytes());
    }
    MemoryStructuralResidentEvidence {
        abi: MEMORY_STRUCTURAL_RESIDENT_EVIDENCE_ABI,
        provider_id: PROVIDER_ID.to_owned(),
        repository: CANONICAL_REPOSITORY.to_owned(),
        revision: CANONICAL_REVISION.to_owned(),
        variant: artifact.tier.directory().to_owned(),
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
    // sc-22736: Q4/Q8 pass this gate so a WEIGHTS-FREE SELECTOR can be built for the two packed
    // tiers this lane ships. A `MemoryContractSurfaceSpec` carries its tier the only way a spec
    // can — in `LoadSpec::quantize` (`MemoryContractSurfaceTier::load_spec`) — so refusing
    // `quantize` here left `q4` and `q8` with no constructible witness at all, while the tier axis
    // is exactly what the witness set exists to enumerate.
    //
    // A PRODUCTION load still refuses it, unchanged: on this engine the tier is the DIRECTORY, and
    // `ArtifactReceipt::capture` rejects a canonical-tier load that also asks for a second on-load
    // quantization. That refusal — not this gate — is what keeps the identity bound to the
    // artifact, and `production_calibration_identity` withholds on `quantize` independently of
    // both.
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
            "{PROVIDER_ID}: load is outside the canonical bf16/q8/q4 animation surface"
        )));
    }
    gen_core::reject_unknown_components(spec, &[], PROVIDER_ID)
}

/// Architecture axes for the SCAIL-2 route (epic SC-22657, E2).
///
/// [`Scail2Config::scail2_14b`](crate::config::Scail2Config::scail2_14b) wraps
/// `WanModelConfig::scail2_14b`, this workspace's mirror of the upstream `config-14b.json`, and
/// `Scail2Config::from_model_dir` overlays a snapshot's own keys onto it at load.
///
/// `latent_channels` is `vae_z_dim` (16), NOT the DiT's `in_dim` (20): those four extra channels are
/// the binary i2v mask concatenated onto the latent, which the autoencoder neither produces nor
/// consumes. SCAIL-2 decodes through the Wan z16 **video** autoencoder, so `vae_temporal_scale` is a
/// real value here.
///
/// When `spec` names a materialized snapshot directory this re-runs `Scail2Config::from_model_dir`
/// — the loader's own parse — so the published axes are the snapshot's rather than the preset's.
/// On the weights-free surface there is no config to read and the preset is what the loader would
/// itself start from.
fn architecture_facts(spec: &LoadSpec) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    architecture_facts_with_compute(spec, crate::compute_bf16_opt_in())
}

/// The derivation with the denoiser's compute selection passed in, so both sides of the
/// `SCAIL2_COMPUTE_BF16` hatch are reachable from a test without mutating process environment
/// shared by every other test in the binary.
fn architecture_facts_with_compute(
    spec: &LoadSpec,
    compute_bf16: bool,
) -> mlx_gen::gen_core::MemoryArchitectureFacts {
    let wan = mlx_gen::architecture_facts::materialized_root(spec)
        .and_then(|root| crate::config::Scail2Config::from_model_dir(root).ok())
        .unwrap_or_else(crate::config::Scail2Config::scail2_14b)
        .wan;
    let (_, patch_h, patch_w) = wan.patch_size;
    let (temporal_stride, spatial_stride, _) = wan.vae_stride;
    mlx_gen::gen_core::MemoryArchitectureFacts {
        attention_heads: mlx_gen::architecture_facts::axis(wan.num_heads),
        // The exactness-gated helper, NOT `axis(wan.head_dim())` (SC-22667). `head_dim()` is a
        // plain `dim / num_heads`: `Scail2Config::from_model_dir` overlays snapshot keys with no
        // validation, so a non-uniform stack published a rounded, fabricated width and a
        // `"num_heads": 0` divided by zero before `axis` could decline anything.
        head_dim: mlx_gen::architecture_facts::head_dim(wan.dim, wan.num_heads),
        transformer_blocks: mlx_gen::architecture_facts::axis(wan.num_layers),
        // A single scalar can only describe a square patch; an anisotropic one has no honest value.
        patch_size: (patch_h == patch_w)
            .then(|| mlx_gen::architecture_facts::axis(patch_h))
            .flatten(),
        latent_channels: mlx_gen::architecture_facts::axis(wan.vae_z_dim),
        vae_spatial_scale: mlx_gen::architecture_facts::axis(spatial_stride),
        vae_temporal_scale: mlx_gen::architecture_facts::axis(temporal_stride),
        // SCAIL-2 is the exception in this family: `generate.rs` sets the denoiser's compute dtype
        // to `Dtype::Float32` unless `SCAIL2_COMPUTE_BF16=1` is set, because the bf16 quantized
        // matmul overflows to NaN at this route's long sequences (sc-5681). SC-22667: this used to
        // hardcode 4 while naming that hatch in its own comment, so an opted-in run published a 2x
        // over-estimate of every activation. Both sides now read the same predicate.
        activation_dtype_width: Some(if compute_bf16 {
            mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH
        } else {
            mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH
        }),
        attention_score_budget_elements: None,
    }
}

const SCAIL2_FORMULA_VARIABLES: &[MemoryFormulaVariable] = &[
    MemoryFormulaVariable::AssetBytes,
    MemoryFormulaVariable::PixelCount,
    MemoryFormulaVariable::FrameCount,
    MemoryFormulaVariable::BatchCount,
    MemoryFormulaVariable::OverlayBytes,
];

fn static_preset_architecture_facts() -> RouteStaticArchitectureFacts {
    let wan = crate::config::Scail2Config::scail2_14b().wan;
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
        activation_dtype_width: Some(if crate::compute_bf16_opt_in() {
            mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH
        } else {
            mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH
        }),
    }
}

const SCAIL2_DECODE_TILE_EDGES: &[u32] = &[384, 320, 256, 192];
const SCAIL2_DECODE_OVERLAPS: &[u32] = &[64];
/// Same trunk and token counts as Wan 14B; see `gen_core_memory_wan::MLX_ATTENTION_CHUNK_SIZES` for
/// the measurement behind the value.
pub(crate) const SCAIL2_ATTENTION_CHUNK_SIZES: &[u32] = &[1 << 30];
const SCAIL2_TRANSFORMER_WINDOW_SIZES: &[u32] = &[1, 2, 4, 8];
const SCAIL2_TRANSFORMER_WINDOW_COMPONENTS: &[gen_core::TransformerComponent] =
    &[gen_core::TransformerComponent::Dit];

pub(crate) fn staged_from_memory(memory: Option<gen_core::GenerationMemory>) -> bool {
    memory.is_some_and(|m| m.stage_residency || m.chunk_attention || m.stream_transformer_blocks)
}

pub(crate) fn attention_budget_from_memory(
    memory: Option<gen_core::GenerationMemory>,
) -> mlx_gen::Result<mlx_gen::attention::AttentionBudget> {
    let Some(memory) = memory else {
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    };
    if !memory.chunk_attention {
        if memory.attention_chunk_size.is_some() {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{PROVIDER_ID}: attention_chunk_size requires chunk_attention"
            )));
        }
        return Ok(mlx_gen::attention::AttentionBudget::UNBOUNDED);
    }
    let size = memory
        .attention_chunk_size
        .unwrap_or(SCAIL2_ATTENTION_CHUNK_SIZES[0]);
    if size == 0 {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{PROVIDER_ID}: attention_chunk_size must be > 0"
        )));
    }
    Ok(mlx_gen::attention::AttentionBudget::from_score_elements(
        u64::from(size),
        true,
    ))
}

pub(crate) fn transformer_window_from_memory(
    memory: Option<gen_core::GenerationMemory>,
) -> mlx_gen::Result<Option<usize>> {
    let Some(memory) = memory else {
        return Ok(None);
    };
    if !memory.stream_transformer_blocks {
        if memory.transformer_window_size.is_some() || memory.transformer_window_component.is_some()
        {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{PROVIDER_ID}: transformer window parameters require stream_transformer_blocks"
            )));
        }
        return Ok(None);
    }
    if let Some(component) = memory.transformer_window_component {
        if !SCAIL2_TRANSFORMER_WINDOW_COMPONENTS.contains(&component) {
            return Err(mlx_gen::Error::Unsupported(format!(
                "{PROVIDER_ID}: unsupported transformer window component {component:?}"
            )));
        }
    }
    let window = memory
        .transformer_window_size
        .unwrap_or(SCAIL2_TRANSFORMER_WINDOW_SIZES[0]);
    if window == 0 {
        return Err(mlx_gen::Error::Unsupported(format!(
            "{PROVIDER_ID}: transformer_window_size must be > 0"
        )));
    }
    Ok(Some(window as usize))
}

pub(crate) fn explicit_decode_tiling(
    memory: Option<gen_core::GenerationMemory>,
) -> mlx_gen::Result<Option<mlx_gen::tiling::TilingConfig>> {
    mlx_gen::request_scope::explicit_decode_tiling_with_law(
        PROVIDER_ID,
        &gen_core::SCAIL2_TILING_LAW,
        memory,
        SCAIL2_DECODE_TILE_EDGES,
        SCAIL2_DECODE_OVERLAPS,
        |_, _| Ok(()),
    )
}

pub(crate) fn scail2_memory_contract_spec() -> RouteMemoryContractSpec {
    RouteMemoryContractSpec {
        resident_only: false,
        surface_universe: RouteMemorySurfaceUniverse::StandardMlx,
        backend: RouteMemoryBackendSpec::MLX_STANDARD,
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
            base_variables: SCAIL2_FORMULA_VARIABLES,
            include_attention_chunk_when_implemented: true,
            include_transformer_window_when_implemented: true,
            include_overlay_when_resident_overlay_present: false,
            static_resident_components: &[],
            include_decode_tile_when_implemented: true,
            formula_phases_override: None,
        },
        calibration: RouteCalibrationSpec {
            weights_free: RouteCalibrationSource::Fixed(WEIGHTS_FREE_CONFORMANCE_FINGERPRINT),
            production_default: RouteCalibrationSource::None,
            route_aliases: &[],
        },
        architecture: RouteMemoryArchitectureSpec::Static(static_preset_architecture_facts()),
        phase_facts: None,
        load_rules: RouteMemoryLoadRules {
            require_dir_in_weights_free: true,
            require_dir_in_production: true,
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
        lifecycle_phases_override: Some(&[
            MemoryPhase::Conditioning,
            MemoryPhase::Denoise,
            MemoryPhase::Decode,
        ]),
        default_engagement_exclusions: &[],
        pinned_load_shape: None,
    }
}

pub(crate) fn runtime_facts(
    provider_id: &str,
    spec: &LoadSpec,
) -> gen_core::Result<RouteMemoryRuntimeFacts> {
    if provider_id != PROVIDER_ID {
        return Err(gen_core::Error::Unsupported(format!(
            "unknown SCAIL-2 provider {provider_id}"
        )));
    }
    let (adapters, artifact, _) = PreparedMemory::capture_verified_artifacts(spec)?;
    Ok(PreparedMemory::runtime_facts_from_parts(
        spec,
        &artifact,
        !adapters.is_empty(),
    ))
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
/// what `PreparedMemory::prepare` seals and nothing else: it opens the same artifact, runs the same
/// canonical-tier proof, and fails the same way for a non-canonical root.
pub fn structural_resident_evidence(
    spec: &LoadSpec,
) -> gen_core::Result<MemoryStructuralResidentEvidence> {
    PreparedMemory::prepare(spec).map(|prepared| prepared.structural_evidence)
}

/// Weights-free catalog contract derived from `route_scail2()`. Production loads still require
/// the immutable canonical receipt in [`PreparedMemory::prepare`].
///
/// The identity here is the isolated [`WEIGHTS_FREE_CONFORMANCE_FINGERPRINT`] (sc-22736), never a
/// string [`production_calibration_fingerprint`] can mint: there is no artifact, no pin and no
/// byte on this surface, so a registry conformance contract must not be admissible as measured
/// evidence for any cell. Publishing an explicit conformance identity rather than `None` also
/// means a consumer holding a *production* handshake is rejected by
/// [`gen_core::standard_memory_strategy_safety_check`] here instead of being silently waved
/// through the "no calibration declared" arm.
#[cfg(test)]
fn weights_free_resident_contract(spec: &LoadSpec) -> gen_core::Result<MemoryProviderContract> {
    crate::pipeline::route_scail2().weights_free_memory_contract(spec)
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
    mlx_gen::request_scope::admit(gen_core::standard_memory_strategy_safety_check(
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
    ) || request.width == 0
        || request.height == 0
        || !PUBLIC_BUCKETS.contains(&(request.width, request.height))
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
    let _ = explicit_decode_tiling(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    let _ = attention_budget_from_memory(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    let _ = transformer_window_from_memory(request.memory)
        .map_err(|err| gen_core::Error::Unsupported(err.to_string()))?;
    Ok(())
}

pub(crate) fn scail2_component_lifetimes() -> gen_core::Result<ComponentLifetimes> {
    Ok(ComponentLifetimes::from_residency_surface(
        &crate::pipeline::route_scail2().structure.residency,
    ))
}

pub(crate) fn prepare_execution<'a>(
    memory: &'a PreparedMemory,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'a>>> {
    memory.artifact.ensure_unchanged()?;
    validate_context_identity(memory, context)?;
    validate_route(&memory.contract, memory.tier, context)?;
    let lifetimes = scail2_component_lifetimes()?;
    let plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
        PROVIDER_ID,
        &memory.contract,
        context,
    )?
    .with_default_frames(context.geometry.frames)
    .with_transformer_blocks(40)?
    .with_component_lifetimes(Some(lifetimes));
    let active_guard = Rc::new(RefCell::new(ActiveScail2Context::new(
        Arc::clone(&memory.active_context),
        context.clone(),
    )));
    let apply_guard = Rc::clone(&active_guard);
    let structural_evidence = memory.structural_evidence.clone();
    let expected_context = context.clone();
    Ok(Some(plan.into_handle_with_hooks(
        move |_execution, request| {
            validate_structural_request_identity(&structural_evidence, &expected_context, request)?;
            apply_guard.borrow_mut().arm();
            Ok(())
        },
        move |_outcome| {
            active_guard.borrow_mut().disarm();
            mlx_gen::request_scope::mlx_device_cleanup()
        },
    )))
}

fn is_weights_free_contract(contract: &MemoryProviderContract) -> bool {
    contract
        .calibration
        .as_ref()
        .is_some_and(|id| id.fingerprint == WEIGHTS_FREE_CONFORMANCE_FINGERPRINT)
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
    fixture.request.prompt = "weights-free SCAIL-2 MLX memory behavior".to_owned();
    Ok(vec![fixture])
}

fn scail2_prepare_registered_execution(
    spec: &LoadSpec,
    contract: &MemoryProviderContract,
    context: &MemoryRunContext,
) -> gen_core::Result<Option<MemoryRunHandle<'static>>> {
    if !is_weights_free_contract(contract) {
        let prepared = PreparedMemory::prepare(spec)?;
        validate_context_identity(&prepared, context)?;
        validate_route(&prepared.contract, prepared.tier, context)?;
        let lifetimes = scail2_component_lifetimes()?;
        let plan = mlx_gen::request_scope::MlxExecutionPlan::from_contract(
            PROVIDER_ID,
            &prepared.contract,
            context,
        )?
        .with_default_frames(context.geometry.frames)
        .with_transformer_blocks(40)?
        .with_component_lifetimes(Some(lifetimes));
        return Ok(Some(plan.into_handle_with_action(|_| {
            mlx_gen::request_scope::mlx_device_cleanup()
        })));
    }
    let tier = weights_free_tier(spec)?;
    validate_route(contract, tier, context)?;
    let lifetimes = scail2_component_lifetimes()?;
    let plan =
        mlx_gen::request_scope::MlxExecutionPlan::from_contract(PROVIDER_ID, contract, context)?
            .with_default_frames(context.geometry.frames)
            .with_transformer_blocks(40)?
            .with_component_lifetimes(Some(lifetimes));
    Ok(Some(plan.into_handle_with_action(|_| {
        mlx_gen::request_scope::mlx_device_cleanup()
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
    use mlx_gen::{Conditioning, GenerationRequest, Image, ReplacementMode};

    /// Each chunk costs a GPU evaluation, so a small budget dominates render time. 40,560 tokens is
    /// 832x480 at 77 frames.
    #[test]
    fn attention_budget_keeps_video_chunks_large() {
        for size in SCAIL2_ATTENTION_CHUNK_SIZES {
            let rows = gen_core::attention_budget::AttentionBudget::from_score_elements(
                u64::from(*size),
                true,
            )
            .query_block(1, 40, 40_560, 40_560);
            assert!(
                rows >= 256,
                "{size} leaves only {rows} query rows per chunk"
            );
        }
    }

    /// sc-22736 (epic sc-22723, E1): the MLX witness set covers EVERY shipped tier.
    ///
    /// `SceneWorks/scail2-mlx` ships `bf16`, `q8` and `q4`, and this lane opens all three, but the
    /// witness set filtered itself to `bf16` and `validate_load_spec` refused any `quantize` at all
    /// — so the two packed cells of this lane had no constructible weights-free contract, and a
    /// consumer resolving one fell through to `PreparedMemory::prepare`, which opens the artifact.
    ///
    /// The tier set is spelled out against the shared MLX default rather than counted, so a filter
    /// that drops one tier or a shared default that grows one is a red test either way. Each
    /// selector is then actually BUILT, which is what a witness set claims and what a `quantize`
    /// rejection would break.
    ///
    /// Failing mutations, both run: restore the `tier == Bf16` filter on `resident_surface_specs`;
    /// restore `spec.quantize.is_some()` in `validate_load_spec`.
    #[test]
    fn the_weights_free_witness_set_covers_every_shipped_tier() {
        let route = crate::pipeline::route_scail2();
        let surfaces = route.memory_contract_surface_specs().unwrap();
        assert_eq!(
            route.derive_memory_contract_surfaces().unwrap().len(),
            surfaces.len(),
            "S+D+A+T SCAIL-2 derives every standard MLX surface"
        );
        assert_eq!(
            surfaces
                .iter()
                .map(|surface| surface.selector.id().to_owned())
                .collect::<std::collections::BTreeSet<_>>(),
            gen_core::mlx_memory_contract_surface_specs()
                .iter()
                .map(|surface| surface.selector.id().to_owned())
                .collect::<std::collections::BTreeSet<_>>(),
            "the MLX SCAIL-2 witness set is the shared MLX default, unfiltered"
        );
        let mut tiers = std::collections::BTreeSet::new();
        for surface in &surfaces {
            let contract = weights_free_resident_contract(&surface.spec).unwrap_or_else(|error| {
                panic!("{}: {error}", surface.selector.id());
            });
            assert_eq!(
                contract
                    .calibration
                    .as_ref()
                    .map(|identity| identity.fingerprint.as_str()),
                Some(WEIGHTS_FREE_CONFORMANCE_FINGERPRINT),
                "{}: a witness must never publish a production identity",
                surface.selector.id()
            );
            tiers.insert(surface.selector.tier);
        }
        assert_eq!(
            tiers,
            [
                gen_core::MemoryContractSurfaceTier::Bf16,
                gen_core::MemoryContractSurfaceTier::Q4,
                gen_core::MemoryContractSurfaceTier::Q8,
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
        );
    }

    /// AC (SC-22662): the SCAIL-2 contract publishes the axes of the Wan-derived trunk and the
    /// z16 video VAE this crate declares, and passes the shared facts conformance check.
    #[test]
    fn architecture_facts_follow_the_scail2_14b_config() {
        for surface in crate::pipeline::route_scail2()
            .memory_contract_surface_specs()
            .unwrap()
        {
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
                    // `vae_z_dim`, not the DiT's `in_dim` 20 — those four extra channels are the
                    // binary i2v mask, which the autoencoder never sees.
                    latent_channels: Some(16),
                    vae_spatial_scale: Some(8),
                    // A video autoencoder: four frames per latent unit.
                    vae_temporal_scale: Some(4),
                    // f32 by default; bf16 is the `SCAIL2_COMPUTE_BF16=1` opt-in (sc-5681).
                    activation_dtype_width: Some(4),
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

    /// Feature-end review (SC-22667, E2): `head_dim` must come from the exactness-gated helper.
    /// `Scail2Config::from_model_dir` overlays snapshot keys with no validation, so the old
    /// `axis(wan.head_dim())` published a rounded, fabricated per-head width for a non-uniform
    /// stack — and divided by zero outright for `"num_heads": 0`.
    ///
    /// Mutation that fails this: restoring `axis(wan.head_dim())` — the first case then publishes
    /// `Some(128)` for a hidden dimension no head count divides, and the second panics.
    #[test]
    fn head_width_is_declined_for_a_non_uniform_or_degenerate_head_stack() {
        let preset = crate::config::Scail2Config::scail2_14b();

        let uneven_dir = tempfile::tempdir().unwrap();
        let mut uneven = scail2_config_json(&preset);
        uneven["dim"] = serde_json::json!(5121);
        let facts = architecture_facts(&spec_for_config(uneven_dir.path(), &uneven));
        assert_eq!(facts.attention_heads, Some(40));
        assert_eq!(
            facts.head_dim, None,
            "40 heads do not divide 5121; a rounded quotient would invent a width"
        );

        let headless_dir = tempfile::tempdir().unwrap();
        let mut headless = scail2_config_json(&preset);
        headless["num_heads"] = serde_json::json!(0);
        let facts = architecture_facts(&spec_for_config(headless_dir.path(), &headless));
        assert_eq!(facts.attention_heads, None);
        assert_eq!(facts.head_dim, None);
    }

    /// Feature-end review (SC-22667, E2): the published activation width must track the dtype the
    /// denoiser actually computes in. `generate` runs f32 by default and bf16 under
    /// `SCAIL2_COMPUTE_BF16=1`; the contract used to hardcode 4 while its own comment named that
    /// hatch, so an opted-in run published a 2x over-estimate.
    ///
    /// Mutation that fails this: hardcoding `FLOAT32_ACTIVATION_WIDTH` again — the bf16 leg then
    /// reports 4.
    #[test]
    fn the_activation_width_follows_the_denoiser_compute_hatch() {
        let spec = weights_free_spec();
        assert_eq!(
            architecture_facts_with_compute(&spec, false).activation_dtype_width,
            Some(mlx_gen::architecture_facts::FLOAT32_ACTIVATION_WIDTH)
        );
        assert_eq!(
            architecture_facts_with_compute(&spec, true).activation_dtype_width,
            Some(mlx_gen::architecture_facts::HALF_ACTIVATION_WIDTH)
        );
        // Nothing else on the axis set moves with it.
        let f32_facts = architecture_facts_with_compute(&spec, false);
        let bf16_facts = architecture_facts_with_compute(&spec, true);
        assert_eq!(f32_facts.attention_heads, bf16_facts.attention_heads);
        assert_eq!(f32_facts.head_dim, bf16_facts.head_dim);
        assert_eq!(f32_facts.transformer_blocks, bf16_facts.transformer_blocks);
    }

    /// A spec whose weights directory is the registry's never-created contract-surface sentinel:
    /// the weights-free path, where the preset is the only geometry there is.
    fn weights_free_spec() -> LoadSpec {
        LoadSpec::new(mlx_gen::gen_core::WeightsSource::Dir(
            "/__sceneworks_memory_contract_surface__".into(),
        ))
    }

    /// The upstream `config-14b.json` keys `Scail2Config::from_model_dir` actually reads.
    fn scail2_config_json(cfg: &crate::config::Scail2Config) -> serde_json::Value {
        serde_json::json!({
            "in_dim": cfg.wan.in_dim,
            "out_dim": cfg.wan.out_dim,
            "dim": cfg.wan.dim,
            "ffn_dim": cfg.wan.ffn_dim,
            "num_heads": cfg.wan.num_heads,
            "num_layers": cfg.wan.num_layers,
            "mask_dim": cfg.mask_dim,
        })
    }

    fn spec_for_config(dir: &std::path::Path, config: &serde_json::Value) -> LoadSpec {
        std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
        LoadSpec::new(mlx_gen::gen_core::WeightsSource::Dir(dir.to_path_buf()))
    }

    /// AC (SC-22662, review follow-up): on the **materialized** path the axes are the snapshot's
    /// own, because `Scail2Config::from_model_dir` overlays that snapshot's `config.json` over the
    /// preset. A fixture mirroring the reference config agrees with the weights-free preset path;
    /// a fixture with mutated keys publishes the mutated axes — which is what the unconditional
    /// `architecture_facts()` this function replaced would fail.
    #[test]
    fn materialized_axes_come_from_the_snapshot_rather_than_the_preset() {
        let preset = crate::config::Scail2Config::scail2_14b();

        let mirror = tempfile::tempdir().unwrap();
        assert_eq!(
            architecture_facts(&spec_for_config(
                mirror.path(),
                &scail2_config_json(&preset)
            )),
            architecture_facts(&weights_free_spec()),
            "a snapshot mirroring the reference config must publish the preset's axes"
        );

        let mutated_dir = tempfile::tempdir().unwrap();
        let mut mutated = scail2_config_json(&preset);
        mutated["num_layers"] = serde_json::json!(7);
        mutated["dim"] = serde_json::json!(2560);
        let mutated_facts = architecture_facts(&spec_for_config(mutated_dir.path(), &mutated));
        assert_eq!(
            (mutated_facts.transformer_blocks, mutated_facts.head_dim),
            // 2560 / 40 heads.
            (Some(7), Some(64)),
            "the materialized path must publish the snapshot's geometry, not the preset's"
        );
    }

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
        let eager = weights_free_resident_contract(&eager_spec).unwrap();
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
        let deferred = weights_free_resident_contract(&deferred_spec).unwrap();
        gen_core_testkit::check_memory_strategy_contract(&deferred).unwrap();
        for strategy in MemoryStrategy::ALL {
            assert_eq!(
                deferred.capability(strategy).unwrap().support,
                MemoryStrategySupport::Implemented
            );
        }

        let registry = crate::provider_registry().unwrap();
        gen_core_testkit::memory_strategy_registry_conformance(&registry, &eager_spec);
        gen_core_testkit::memory_execution_registry_conformance(&registry, &eager_spec);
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

    fn write_tensor(path: &Path, name: &str, bytes: usize) {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let data = vec![7_u8; bytes];
        let view = TensorView::new(Dtype::U8, vec![bytes], &data).unwrap();
        std::fs::write(path, serialize([(name, view)], None).unwrap()).unwrap();
    }

    fn write_hybrid(path: &Path) {
        use safetensors::{serialize, tensor::TensorView, Dtype};
        let folded = vec![3_u8; 11];
        let residual = vec![5_u8; 13];
        let folded_view = TensorView::new(Dtype::U8, vec![folded.len()], &folded).unwrap();
        let residual_view = TensorView::new(Dtype::U8, vec![residual.len()], &residual).unwrap();
        std::fs::write(
            path,
            serialize(
                [
                    ("block.diff", folded_view),
                    ("block.lora_up", residual_view),
                ],
                None,
            )
            .unwrap(),
        )
        .unwrap();
    }

    pub(crate) fn fixture_spec(
        tier: &str,
        adapter_shape: Option<(&str, AdapterKind)>,
    ) -> (tempfile::TempDir, LoadSpec) {
        let temp = tempfile::tempdir().unwrap();
        let root = temp
            .path()
            .join("models--SceneWorks--scail2-mlx")
            .join("snapshots")
            .join(CANONICAL_REVISION)
            .join(tier);
        std::fs::create_dir_all(&root).unwrap();
        let multiplier = match tier {
            "q4" => 1,
            "q8" => 2,
            "bf16" => 4,
            _ => unreachable!(),
        };
        let config = match tier {
            "q4" => r#"{"quantization":{"bits":4,"group_size":64}}"#,
            "q8" => r#"{"quantization":{"bits":8,"group_size":64}}"#,
            "bf16" => "{}",
            _ => unreachable!(),
        };
        std::fs::write(root.join("config.json"), config).unwrap();
        std::fs::write(root.join("tokenizer.json"), "{}").unwrap();
        for (name, size) in [
            ("t5_encoder.safetensors", 3),
            ("clip.safetensors", 5),
            ("dit.safetensors", 7),
            ("vae.safetensors", 11),
        ] {
            write_tensor(&root.join(name), "weight", size * multiplier);
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(root.clone()));
        spec.resolved_route = Some(PROVIDER_ID.to_owned());
        if let Some((shape, kind)) = adapter_shape {
            let adapter_path = root.join(format!("adapter-{shape}.safetensors"));
            match shape {
                "lora" => write_tensor(&adapter_path, "block.lora_up", 19),
                "lokr" => write_tensor(&adapter_path, "block.lokr_w1", 19),
                "loha" => write_tensor(&adapter_path, "block.hada_w1_a", 19),
                "full" => write_tensor(&adapter_path, "block.diff", 17),
                "hybrid" => write_hybrid(&adapter_path),
                _ => unreachable!(),
            }
            spec.adapters
                .push(gen_core::AdapterSpec::new(adapter_path, 0.75, kind));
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
    fn measured_load_shapes_bind_distinct_native_receipts_and_admit_full_optimization() {
        let request = request("animation", 832, 480, 45);
        for tier in ["bf16", "q4", "q8"] {
            let (_temp, spec) = fixture_spec(tier, None);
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
                    format!("scail2-14b-{tier}-mlx-{composition}-v1")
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
                attention_chunk_size: Some(SCAIL2_ATTENTION_CHUNK_SIZES[0]),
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

    #[test]
    fn prepared_memory_fixtures_bind_all_tiers_and_adapter_realizations() {
        let variants = [
            None,
            Some(("lora", AdapterKind::Lora)),
            Some(("lokr", AdapterKind::Lokr)),
            // LoHa shares the metadata adapter-kind carrier with LoKr in the current ABI; its
            // tensor inventory remains distinct in the loader receipt.
            Some(("loha", AdapterKind::Lokr)),
            Some(("full", AdapterKind::Lora)),
            Some(("hybrid", AdapterKind::Lora)),
        ];
        let mut tier_bytes = Vec::new();
        for tier in ["q4", "q8", "bf16"] {
            for variant in variants {
                let (_temp, spec) = fixture_spec(tier, variant);
                let prepared = PreparedMemory::prepare(&spec).unwrap();
                // sc-22736: the production identity is per-artifact-tier, and it is *withheld*
                // whenever an adapter overlays the sealed tier — an overlaid run is not the cell a
                // measurement was taken on.
                let expected = variant.is_none().then(|| {
                    production_calibration_fingerprint(match tier {
                        "q4" => Some(Quant::Q4),
                        "q8" => Some(Quant::Q8),
                        _ => None,
                    })
                    .unwrap()
                });
                assert_eq!(
                    prepared
                        .contract
                        .calibration
                        .as_ref()
                        .map(|identity| identity.fingerprint.clone()),
                    expected,
                    "{tier}/{variant:?}"
                );
                assert!(prepared.contract.asset_facts.base_bytes > 0);
                assert_eq!(
                    prepared.structural_evidence.adapter_count,
                    spec.adapters.len() as u32
                );
                let folded = matches!(variant.map(|entry| entry.0), Some("full" | "hybrid"));
                assert_eq!(
                    prepared.structural_evidence.request_transient_bytes > 0,
                    folded
                );
                if variant.is_none() {
                    tier_bytes.push(prepared.contract.asset_facts.base_bytes);
                }
            }
        }
        assert!(tier_bytes.windows(2).all(|pair| pair[0] < pair[1]));
    }

    #[test]
    fn prepared_memory_refuses_repo_and_post_receipt_mutation() {
        let (_temp, spec) = fixture_spec("q4", Some(("hybrid", AdapterKind::Lora)));
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        std::fs::write(&spec.adapters[0].path, b"mutated").unwrap();
        assert!(prepared.ensure_unchanged(&spec.adapters).is_err());

        let (temp, mut crossed) = fixture_spec("q8", None);
        let root = match &crossed.weights {
            WeightsSource::Dir(root) => root.clone(),
            _ => unreachable!(),
        };
        let wrong = temp
            .path()
            .join("models--Other--scail2-mlx")
            .join("snapshots")
            .join(CANONICAL_REVISION)
            .join("q8");
        std::fs::create_dir_all(wrong.parent().unwrap()).unwrap();
        std::fs::rename(root, &wrong).unwrap();
        crossed.weights = WeightsSource::Dir(wrong);
        assert!(PreparedMemory::prepare(&crossed).is_err());

        let (_temp, base_spec) = fixture_spec("bf16", None);
        let base_prepared = PreparedMemory::prepare(&base_spec).unwrap();
        let root = match &base_spec.weights {
            WeightsSource::Dir(root) => root,
            _ => unreachable!(),
        };
        std::fs::write(root.join("dit.safetensors"), b"mutated").unwrap();
        assert!(base_prepared.ensure_unchanged(&base_spec.adapters).is_err());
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
            // The handshake is against whatever the sealed contract publishes — empty when the
            // provider withholds, the production string when it does not (sc-22736).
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
            overlay: (!prepared.adapters.is_empty()).then(|| "adapter".to_owned()),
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

    /// The admitted identity must bind the carrier's *bytes*, not just its declared `WxH`, and the
    /// executing generate must consult the admitted scope (`active_context` was armed and cleared
    /// but never read).
    #[test]
    fn crossed_carrier_pixels_refuse_the_admitted_identity() {
        let (_temp, spec) = fixture_spec("bf16", None);
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        let admitted = request("animation", 832, 480, 45);
        let context = admitted_context(&prepared, &admitted, gen_core::MemoryCacheState::Cold);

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

        let mut handle = prepare_execution(&prepared, &context).unwrap().unwrap();
        assert!(handle.apply_to_request(&mut crossed.clone()).is_err());
        handle.apply_to_request(&mut admitted.clone()).unwrap();

        let mut executing = crossed;
        executing.memory = Some(gen_core::GenerationMemory::default());
        assert!(validate_active_request(&prepared, &executing).is_err());
        let mut exact = admitted;
        exact.memory = Some(gen_core::GenerationMemory::default());
        validate_active_request(&prepared, &exact).unwrap();
        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
        assert!(validate_active_request(&prepared, &exact).is_err());
        let plain = request("animation", 832, 480, 45);
        assert!(plain.memory.is_none());
        validate_active_request(&prepared, &plain).unwrap();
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
        let Conditioning::ControlClip { frames, .. } = &mut short_frame.conditioning[2] else {
            unreachable!()
        };
        frames[3].pixels.truncate(832 * 480 * 3 - 1);
        assert!(validate_generation_request(&short_frame).is_err());
        let mut empty_mask = request("animation", 832, 480, 45);
        let Conditioning::ControlClip { mask, .. } = &mut empty_mask.conditioning[2] else {
            unreachable!()
        };
        mask[2].pixels.clear();
        assert!(validate_generation_request(&empty_mask).is_err());
    }

    #[test]
    fn safety_and_begin_bind_cold_warm_identity_and_reject_crossing() {
        let variants = [
            None,
            Some(("lora", AdapterKind::Lora)),
            Some(("lokr", AdapterKind::Lokr)),
            Some(("loha", AdapterKind::Lokr)),
            Some(("full", AdapterKind::Lora)),
            Some(("hybrid", AdapterKind::Lora)),
        ];
        for tier in ["q4", "q8", "bf16"] {
            for variant in variants {
                let (_temp, spec) = fixture_spec(tier, variant);
                let prepared = PreparedMemory::prepare(&spec).unwrap();
                for mode in ["animation", "replacement"] {
                    let mut req = request(mode, 832, 480, 45);
                    req.seed = Some(44);
                    for cache in [
                        gen_core::MemoryCacheState::Cold,
                        gen_core::MemoryCacheState::Warm,
                    ] {
                        let context = admitted_context(&prepared, &req, cache);
                        assert_eq!(
                            safety_check(&prepared, &context),
                            MemorySafetyDecision::Accept
                        );
                        let mut handle = prepare_execution(&prepared, &context).unwrap().unwrap();
                        let mut exact = req.clone();
                        handle.apply_to_request(&mut exact).unwrap();
                        handle.finish(gen_core::MemoryRunOutcome::Complete).unwrap();
                        let mut crossed = context.clone();
                        crossed.evidence_revision.replace_range(0..1, "f");
                        assert!(matches!(
                            safety_check(&prepared, &crossed),
                            MemorySafetyDecision::Reject { .. }
                        ));
                    }
                }
            }
        }
        let (_temp, spec) = fixture_spec("q8", Some(("lora", AdapterKind::Lora)));
        let prepared = PreparedMemory::prepare(&spec).unwrap();
        let req = request("replacement", 832, 480, 45);
        let context = admitted_context(&prepared, &req, gen_core::MemoryCacheState::Cold);
        let mut wrong_contract = prepared.contract.clone();
        wrong_contract.asset_facts.base_bytes += 1;
        assert!(matches!(
            (MEMORY_REGISTRATION.safety_check)(&spec, &wrong_contract, &context),
            MemorySafetyDecision::Reject { .. }
        ));
    }

    /// The Candle peer's bf16 production string, repeated here as a literal on purpose.
    ///
    /// `candle-gen-scail2` is not a dependency of this crate, so naming the peer's string is the
    /// only way to prove the two lanes do not collide. Both lanes seal receipts over the *same*
    /// `SceneWorks/scail2-mlx@<rev>/bf16` snapshot — the manifest ships one repository to both — so
    /// a backend-free identity would let an MLX measurement be read as Candle evidence.
    const CANDLE_PEER_BF16_FINGERPRINT: &str = "scail2-14b-bf16-candle-resident-eager-v1";

    #[test]
    fn the_mlx_tier_identities_name_their_lane_and_never_collide_with_the_candle_peer() {
        for (quant, expected) in [
            (None, "scail2-14b-bf16-mlx-resident-eager-v1"),
            (Some(Quant::Q4), "scail2-14b-q4-mlx-resident-eager-v1"),
            (Some(Quant::Q8), "scail2-14b-q8-mlx-resident-eager-v1"),
        ] {
            let published = production_calibration_fingerprint(quant).unwrap();
            assert_eq!(published, expected);
            assert!(published.contains(CALIBRATION_BACKEND));
            assert_ne!(published, CANDLE_PEER_BF16_FINGERPRINT);
        }
        // The three tiers are three distinct cells, not one string with a decoration.
        let all = [None, Some(Quant::Q4), Some(Quant::Q8)]
            .map(|quant| production_calibration_fingerprint(quant).unwrap());
        for (index, left) in all.iter().enumerate() {
            for right in &all[index + 1..] {
                assert_ne!(left, right);
            }
        }
    }
}

/// sc-27307: every production calibration fingerprint this family can publish, pinned byte for
/// byte across the move to a [`gen_core::MemoryFingerprintTable`].
#[cfg(test)]
mod fingerprint_pin_tests {
    use super::*;

    #[test]
    fn production_calibration_fingerprints_are_pinned() {
        let seen: Vec<_> = [None, Some(Quant::Q4), Some(Quant::Q8), Some(Quant::Nvfp4)]
            .into_iter()
            .map(production_calibration_fingerprint)
            .collect();
        assert_eq!(
            seen,
            vec![
                Some("scail2-14b-bf16-mlx-resident-eager-v1".to_owned()),
                Some("scail2-14b-q4-mlx-resident-eager-v1".to_owned()),
                Some("scail2-14b-q8-mlx-resident-eager-v1".to_owned()),
                None,
            ]
        );
    }
}
