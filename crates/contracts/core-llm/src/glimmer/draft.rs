//! The pinned publisher's DFlash2 draft artifacts and target pairings.
//!
//! Unlike the generic load-time affine block drafts, these are exact BF16 or
//! already packed QAD checkpoints. Model execution and accelerator qualification
//! are separate from this metadata contract. In particular, the Q8/BF16-draft
//! pairs are candidates until their real speculative-decode evidence passes.

use crate::adapter::glimmer::{Base, Variant};
use crate::adapter::{peft, resolve_base_config_path_for, verified_seal};
use crate::{
    BlockDraftConfig, BlockDraftFamily, BlockDraftTarget, DecodeBackend, Error, LoadSpec, Result,
    SourceSeal,
};
use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;
use std::sync::LazyLock;

const CONFIG: &str = "config.json";
const WEIGHTS: &str = "model.safetensors";
const INDEX: &str = "model.safetensors.index.json";

/// Stored draft precision. INT4 and NVFP4 are distinct QAD assistants, both
/// using BF16 activations and sliding-window KV (weight-only W4A16).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftTier {
    Bf16,
    Int4,
    Nvfp4,
}

impl DraftTier {
    /// The draft source required for an exact target build on its native backend.
    /// Q8 uses the unmodified BF16 assistant, never either QAD assistant. This
    /// describes the permitted pairing; it does not report learned qualification.
    pub fn for_target(target: Variant, backend: DecodeBackend) -> Result<Self> {
        use DecodeBackend::{CandleCuda, Mlx};
        match (target, backend) {
            (Variant::Bf16, Mlx | CandleCuda)
            | (Variant::MlxQ8, Mlx)
            | (Variant::CandleQ8, CandleCuda) => Ok(Self::Bf16),
            (Variant::Int4, Mlx | CandleCuda) => Ok(Self::Int4),
            // The actual CUDA device must pass the native NVFP4 capability checks.
            (Variant::Nvfp4, CandleCuda) => Ok(Self::Nvfp4),
            _ => Err(Error::Unsupported(format!(
                "no Glimmer DFlash2 pairing for {target:?} on {backend:?}"
            ))),
        }
    }

    /// Exact immutable Hub identity, required runtime file digests and publisher
    /// license/usage-policy digests for acquisition and publication.
    pub fn artifact(self) -> &'static DraftArtifact {
        OFFICIAL
            .drafts
            .iter()
            .find(|draft| draft.tier == self)
            .expect("checked-in Glimmer draft manifest covers every tier")
    }

    fn config(self) -> &'static str {
        match self {
            Self::Bf16 => include_str!("draft/bf16.json"),
            Self::Int4 => include_str!("draft/int4.json"),
            Self::Nvfp4 => include_str!("draft/nvfp4.json"),
        }
    }
}

/// Publisher file identity (SHA-256 of the complete file, not its header).
#[derive(Debug, Deserialize)]
pub struct DraftFile {
    pub path: String,
    pub size: u64,
    pub sha256: String,
}

#[derive(Debug, Deserialize)]
struct HeaderIdentity {
    size: u64,
    sha256: String,
}

/// Each allowed draft snapshot is a single safetensors file and its original
/// config, plus index and quantization sidecar for the packed checkpoints.
#[derive(Debug, Deserialize)]
pub struct DraftArtifact {
    pub tier: DraftTier,
    pub repository: String,
    pub revision: String,
    pub license: String,
    pub files: Vec<DraftFile>,
    pub license_and_usage_files: Vec<DraftFile>,
    safetensors_header: HeaderIdentity,
}

impl DraftArtifact {
    fn weights(&self) -> &DraftFile {
        self.files
            .iter()
            .find(|file| file.path == WEIGHTS)
            .expect("checked-in Glimmer draft weight identity")
    }
}

#[derive(Deserialize)]
struct Manifest {
    schema_version: u32,
    drafts: Vec<DraftArtifact>,
}

static OFFICIAL: LazyLock<Manifest> = LazyLock::new(|| {
    let manifest: Manifest = serde_json::from_str(include_str!(
        "../../../../../release/glimmer-draft-manifest.json"
    ))
    .expect("checked-in Glimmer draft manifest must parse");
    assert_eq!(manifest.schema_version, 1);
    manifest
});

/// Checked geometry and original stored tensor layout for one exact pairing.
/// Shared `BlockDraftConfig` provides the logical DFlash2 geometry and the
/// sampling/caching contract. Its generic Q4/Q8 conversion prices and generic
/// list of quantized matrices do not describe these original packed snapshots.
#[derive(Clone, Debug)]
pub struct DraftPlan {
    tier: DraftTier,
    target: Variant,
    backend: DecodeBackend,
    config: BlockDraftConfig,
}

impl DraftPlan {
    /// Match complete config metadata against the pinned publisher config before
    /// parsing its common DFlash2 architecture. Shape alone cannot identify a
    /// QAD draft's matching target; the exact stored tier is required.
    pub fn new(
        target: Variant,
        backend: DecodeBackend,
        tier: DraftTier,
        raw: &Value,
    ) -> Result<Self> {
        let expected_tier = DraftTier::for_target(target, backend)?;
        if tier != expected_tier {
            return Err(Error::Unsupported(format!(
                "Glimmer {target:?} on {backend:?} requires its {expected_tier:?} DFlash2 draft, got {tier:?}"
            )));
        }
        let expected: Value = serde_json::from_str(tier.config()).expect("checked-in draft config");
        if raw != &expected {
            return Err(Error::Unsupported(format!(
                "Glimmer {tier:?} DFlash2 config differs from the pinned publisher config"
            )));
        }
        let mut config = BlockDraftConfig::from_json(raw)
            .map_err(|reason| Error::Unsupported(reason.to_string()))?;
        config.verifier_family = Some(BlockDraftFamily::Glimmer);
        let target_geometry = BlockDraftTarget {
            family: BlockDraftFamily::Glimmer,
            hidden_size: super::HIDDEN_SIZE,
            num_layers: super::NUM_LAYERS,
            vocab_size: super::VOCAB_SIZE,
            tokenizer_vocab: super::VOCAB_SIZE,
        };
        let mismatches = config.mismatches(&target_geometry);
        if !mismatches.is_empty() {
            return Err(Error::Unsupported(crate::block_draft_refusal_reason(
                &mismatches,
            )));
        }
        Ok(Self {
            tier,
            target,
            backend,
            config,
        })
    }

    pub fn tier(&self) -> DraftTier {
        self.tier
    }

    pub fn target(&self) -> Variant {
        self.target
    }

    pub fn backend(&self) -> DecodeBackend {
        self.backend
    }

    /// The geometry has five taps, noncausal blocks and raw, unscaled target
    /// embeddings and head (draft factors 1.0; no output softcap).
    pub fn config(&self) -> &BlockDraftConfig {
        &self.config
    }

    /// Names, safetensors dtypes and on-disk shapes of every actual stored
    /// tensor. The 36 packed logical weights are `fc` and the seven ordinary
    /// attention/MLP projections per layer. The candidate selector, both
    /// convolution tensors per convolution and norms remain BF16.
    pub fn tensors(&self) -> BTreeMap<String, (&'static str, Vec<usize>)> {
        let mut tensors = BTreeMap::new();
        for (name, shape) in self.config.tensors() {
            let packed = self.tier != DraftTier::Bf16
                && (name == "fc.weight" || name.ends_with("_proj.weight"));
            if !packed {
                tensors.insert(name, ("BF16", shape));
                continue;
            }
            let rows = shape[0];
            let cols = shape[1];
            let module = name.strip_suffix(".weight").expect("logical weight suffix");
            match self.tier {
                DraftTier::Int4 => {
                    tensors.insert(
                        format!("{module}.weight_packed"),
                        ("U8", vec![rows, cols / 2]),
                    );
                    tensors.insert(
                        format!("{module}.weight_scale"),
                        ("F16", vec![rows, cols / 256]),
                    );
                    tensors.insert(
                        format!("{module}.weight_offset"),
                        ("F16", vec![rows, cols / 256]),
                    );
                }
                DraftTier::Nvfp4 => {
                    tensors.insert(name.clone(), ("U8", vec![rows, cols / 2]));
                    tensors.insert(
                        format!("{module}.weight_scale"),
                        ("F8_E4M3", vec![rows, cols / 16]),
                    );
                    tensors.insert(format!("{module}.weight_scale_2"), ("F32", vec![]));
                }
                DraftTier::Bf16 => unreachable!("only packed tiers"),
            }
        }
        tensors
    }

    /// Reject omitted, duplicated or foreign entries, including incorrect packed
    /// scale/offset shapes, before either backend interprets the checkpoint.
    pub fn validate_tensors<'a>(
        &self,
        entries: impl IntoIterator<Item = (&'a str, &'a str, &'a [usize])>,
    ) -> Result<()> {
        let mut expected = self.tensors();
        for (name, dtype, shape) in entries {
            let Some((want_dtype, want_shape)) = expected.remove(name) else {
                return Err(Error::Load(format!(
                    "unexpected or duplicate Glimmer draft tensor {name}"
                )));
            };
            if dtype != want_dtype || shape != want_shape {
                return Err(Error::Load(format!(
                    "Glimmer draft {name}: expected {want_dtype} {want_shape:?}, got {dtype} {shape:?}"
                )));
            }
        }
        if let Some(name) = expected.keys().next() {
            return Err(Error::Load(format!("missing Glimmer draft tensor {name}")));
        }
        Ok(())
    }

    /// Source tensor bytes, excluding the safetensors header. This is the
    /// original stored payload size, not a measured device memory envelope.
    pub fn payload_bytes(&self) -> u64 {
        self.tensors()
            .values()
            .map(|(dtype, shape)| tensor_bytes(dtype, shape))
            .sum()
    }

    fn validate_index(&self, index: &Value) -> Result<()> {
        let weights = index["weight_map"]
            .as_object()
            .ok_or_else(|| Error::Load("missing Glimmer draft weight_map".into()))?;
        let expected = self.tensors();
        if index["metadata"]["total_size"].as_u64() != Some(self.payload_bytes())
            || weights.len() != expected.len()
            || expected
                .keys()
                .any(|name| weights.get(name) != Some(&Value::from(WEIGHTS)))
        {
            return Err(Error::Load(
                "Glimmer draft index disagrees with its tensor layout".into(),
            ));
        }
        Ok(())
    }

    fn validate_header(&self, bytes: &[u8], file_size: u64) -> Result<()> {
        let artifact = self.tier.artifact();
        let identity = &artifact.safetensors_header;
        if file_size != artifact.weights().size
            || bytes.len() as u64 != identity.size
            || format!("{:x}", Sha256::digest(bytes)) != identity.sha256
        {
            return Err(Error::Load(
                "Glimmer draft header/source identity mismatch".into(),
            ));
        }
        let header: Value = parse_json(bytes)?;
        self.validate_header_layout(&header, file_size - 8 - identity.size)
    }

    fn validate_header_layout(&self, header: &Value, payload: u64) -> Result<()> {
        let mut entries: Vec<(String, Entry)> = Vec::new();
        let obj = header
            .as_object()
            .ok_or_else(|| Error::Load("Glimmer draft header is not an object".into()))?;
        for (name, value) in obj {
            if name == "__metadata__" {
                continue;
            }
            let entry = serde_json::from_value(value.clone())
                .map_err(|err| Error::Load(format!("Glimmer draft header {name}: {err}")))?;
            entries.push((name.clone(), entry));
        }
        self.validate_tensors(
            entries
                .iter()
                .map(|(name, e)| (name.as_str(), e.dtype.as_str(), e.shape.as_slice())),
        )?;
        // The exact expected dtype and shape were checked above; the arithmetic
        // below is over those bounded, frozen dimensions only.
        entries.sort_unstable_by_key(|(_, entry)| entry.data_offsets[0]);
        let mut end = 0;
        for (name, entry) in entries {
            if entry.data_offsets != [end, end + tensor_bytes(&entry.dtype, &entry.shape)] {
                return Err(Error::Load(format!(
                    "invalid Glimmer draft tensor byte range {name}"
                )));
            }
            end = entry.data_offsets[1];
        }
        if end != payload || payload != self.payload_bytes() {
            return Err(Error::Load("Glimmer draft payload size mismatch".into()));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn tensor_bytes(dtype: &str, shape: &[usize]) -> u64 {
    let bytes = match dtype {
        "BF16" | "F16" => 2,
        "F32" => 4,
        "U8" | "F8_E4M3" => 1,
        _ => unreachable!("expected Glimmer draft dtype"),
    };
    shape.iter().map(|&dim| dim as u64).product::<u64>() * bytes
}

fn parse_json(bytes: &[u8]) -> Result<Value> {
    let text = std::str::from_utf8(bytes).map_err(|e| Error::Load(e.to_string()))?;
    peft::check_unique(text)?;
    serde_json::from_str(text).map_err(|e| Error::Load(e.to_string()))
}

/// Source plus validated geometry. Keep the seals through device loading and
/// open only `weights()` for tensor reads. Recheck after native reads, as for
/// the immutable target source.
#[derive(Clone, Debug)]
pub struct VerifiedDraft {
    plan: DraftPlan,
    weights: SourceSeal,
    metadata: Vec<SourceSeal>,
}

impl VerifiedDraft {
    pub fn plan(&self) -> &DraftPlan {
        &self.plan
    }

    pub fn weights(&self) -> &Path {
        self.weights.loader_path()
    }

    pub fn ensure_unchanged(&self) -> Result<()> {
        self.metadata
            .iter()
            .chain(std::iter::once(&self.weights))
            .try_for_each(SourceSeal::ensure_unchanged)
    }
}

fn check_file_size(path: &Path, identity: &DraftFile) -> Result<()> {
    let meta = std::fs::metadata(path)?;
    if !meta.is_file() || meta.len() != identity.size {
        return Err(Error::Load(format!(
            "wrong Glimmer draft file size: {}",
            path.display()
        )));
    }
    Ok(())
}

fn verify_file(folder: &Path, identity: &DraftFile, load: &LoadSpec) -> Result<SourceSeal> {
    let path = folder.join(&identity.path);
    check_file_size(&path, identity)?;
    let seal = verified_seal(&path, Some(load))?;
    if seal.require_content_sha256_hex()? != identity.sha256 {
        return Err(Error::Load(format!(
            "wrong Glimmer draft file digest: {}",
            path.display()
        )));
    }
    Ok(seal)
}

fn verify_folder_identity(folder: &Path, artifact: &DraftArtifact) -> Result<()> {
    if let Some((repo, revision)) = peft::hub_identity(folder) {
        if repo != artifact.repository || revision != artifact.revision {
            return Err(Error::Load("foreign Glimmer draft Hub snapshot".into()));
        }
    }
    for item in std::fs::read_dir(folder)? {
        let name = item?.file_name();
        let name = name.to_string_lossy();
        if (name.ends_with(".safetensors")
            || name.ends_with(".safetensors.index.json")
            || matches!(
                name.as_ref(),
                "packed_quant_config.json" | "hf_quant_config.json" | "SOURCE_REVISION.json"
            ))
            && !artifact.files.iter().any(|file| file.path == name)
        {
            return Err(Error::Load(format!("unexpected Glimmer draft file {name}")));
        }
    }
    Ok(())
}

/// Verify a configured Glimmer DFlash2 source against the exact sealed target
/// and its backend. No re-quantization (including the usual generic implicit
/// Q8 draft conversion) or shadow head is permitted for these publisher builds.
/// Metadata files are verified before inspecting/hashing the weight file; the
/// full source digest is checked before device allocation by the caller.
/// License and usage files are recorded for acquisition and verified if present.
/// Device-specific kernel support and learned qualification remain native checks.
pub fn verify_draft(
    load: &LoadSpec,
    base: &Base,
    backend: DecodeBackend,
    source: &Path,
) -> Result<VerifiedDraft> {
    load.verify_source_pins()?;
    base.ensure_unchanged()?;
    let target_config = std::path::absolute(resolve_base_config_path_for(load.source_path())?)?;
    if !base
        .seals()
        .iter()
        .any(|seal| seal.loader_path() == target_config)
    {
        return Err(Error::Load(
            "Glimmer draft target does not match this load's sealed base".into(),
        ));
    }
    if ![
        load.draft_source.as_deref(),
        load.block_draft_source.as_deref(),
    ]
    .into_iter()
    .flatten()
    .any(|path| Path::new(path) == source)
    {
        return Err(Error::InvalidRequest(
            "Glimmer draft source is not configured on this load".into(),
        ));
    }
    if load.draft_quantize.is_some() || load.draft_lm_head_quantize.is_some() {
        return Err(Error::Unsupported(
            "Glimmer DFlash2 requires the exact published precision and raw target head".into(),
        ));
    }
    let tier = DraftTier::for_target(base.variant(), backend)?;
    let artifact = tier.artifact();
    let folder = if source.is_dir() {
        source
    } else if source.file_name().is_some_and(|name| name == WEIGHTS) {
        source
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
    } else {
        return Err(Error::Load(
            "Glimmer draft source must be the snapshot directory or model.safetensors".into(),
        ));
    };
    verify_folder_identity(folder, artifact)?;
    let mut metadata = Vec::new();
    for file in artifact.files.iter().filter(|file| file.path != WEIGHTS) {
        metadata.push(verify_file(folder, file, load)?);
    }
    for file in &artifact.license_and_usage_files {
        if folder.join(&file.path).try_exists()? {
            metadata.push(verify_file(folder, file, load)?);
        }
    }
    let plan = DraftPlan::new(
        base.variant(),
        backend,
        tier,
        &parse_json(&std::fs::read(folder.join(CONFIG))?)?,
    )?;
    if tier != DraftTier::Bf16 {
        plan.validate_index(&parse_json(&std::fs::read(folder.join(INDEX))?)?)?;
    }
    load.check_canceled()?;
    let weights_path = folder.join(WEIGHTS);
    check_file_size(&weights_path, artifact.weights())?;
    let mut file = std::fs::File::open(&weights_path)?;
    let size = file.metadata()?.len();
    let mut len = [0u8; 8];
    file.read_exact(&mut len)?;
    let header_size = u64::from_le_bytes(len);
    if header_size != artifact.safetensors_header.size {
        return Err(Error::Load("invalid Glimmer draft header length".into()));
    }
    let mut header = vec![0; header_size as usize];
    file.read_exact(&mut header)?;
    plan.validate_header(&header, size)?;
    let weights = verify_file(folder, artifact.weights(), load)?;
    let result = VerifiedDraft {
        plan,
        weights,
        metadata,
    };
    result.ensure_unchanged()?;
    base.ensure_unchanged()?;
    load.verify_source_pins()?;
    Ok(result)
}

#[cfg(test)]
mod tests;
