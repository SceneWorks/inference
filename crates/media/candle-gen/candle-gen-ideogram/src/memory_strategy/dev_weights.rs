//! Validate the explicit Ideogram 4.6 artifact selection before pricing or loading its files.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use candle_gen::candle_core::Device;
use candle_gen::gen_core::checkpoint_codec::WeightOnlyDialect;
use candle_gen::gen_core::safetensors_shards::{snapshot_shard_roots, ResolvedShardPath};
use candle_gen::gen_core::{Error, LoadSpec, PinnedWeightsFile, Quant, Result, WeightsSource};
use gen_core_family::ideogram_4_6::artifacts::{
    self, AffineComponent, AffineTier, BF16_SOURCE_REPO, BF16_SOURCE_REVISION, LICENSE_FILE,
    NOTICE_FILE, PACK_MANIFEST, SHARED_SOURCE_FILES,
};
use serde_json::Value;

use super::{bind_snapshot_path, sealed_digest, validate_identity_components};

pub const FP8_SNAPSHOT: &str = "ideogram_4_6_fp8_snapshot";
pub const NF4_SNAPSHOT: &str = "ideogram_4_6_nf4_snapshot";
pub const CONVROT_SNAPSHOT: &str = "ideogram_4_6_convrot_snapshot";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DevTier {
    Bf16,
    Affine(AffineTier),
    Fp8,
    Nf4,
    ConvRot,
}

impl DevTier {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Affine(tier) => tier.label(),
            Self::Fp8 => "fp8",
            Self::Nf4 => "nf4",
            Self::ConvRot => "int8-convrot",
        }
    }

    pub(crate) fn affine_quant(self) -> Option<Quant> {
        match self {
            Self::Affine(AffineTier::Q4) => Some(Quant::Q4),
            Self::Affine(AffineTier::Q8) => Some(Quant::Q8),
            _ => None,
        }
    }

    pub(crate) fn dialect(self) -> Option<WeightOnlyDialect> {
        match self {
            Self::Fp8 => Some(WeightOnlyDialect::RowScaledE4m3),
            Self::Nf4 => Some(WeightOnlyDialect::BitsAndBytesNf4),
            _ => None,
        }
    }

    pub(crate) fn validate_device(self, device: &Device) -> Result<()> {
        let floor = match self {
            Self::Bf16 => return Ok(()),
            Self::Affine(_) | Self::Nf4 => 80,
            Self::Fp8 | Self::ConvRot => 89,
        };
        if candle_gen::cuda_arch::device_compute_cap(device).is_none_or(|cap| cap < floor) {
            return Err(Error::Unsupported(format!(
                "Ideogram 4.6 {} requires a CUDA device at sm_{floor} or newer",
                self.label()
            )));
        }
        Ok(())
    }
}

pub(crate) fn selected_tier(spec: &LoadSpec) -> Result<DevTier> {
    let keys = &spec.components;
    let official = [
        (FP8_SNAPSHOT, DevTier::Fp8),
        (NF4_SNAPSHOT, DevTier::Nf4),
        (CONVROT_SNAPSHOT, DevTier::ConvRot),
    ];
    if let Some(quant) = spec.quantize {
        let tier = AffineTier::from_quant(quant).ok_or_else(|| {
            Error::Unsupported("Ideogram 4.6 quantize selects Q4 or Q8 only".into())
        })?;
        if keys.len() == 2
            && AffineComponent::ALL
                .iter()
                .all(|part| matches!(keys.get(part.id()), Some(WeightsSource::Dir(_))))
        {
            return Ok(DevTier::Affine(tier));
        }
    } else if keys.is_empty() {
        return Ok(DevTier::Bf16);
    } else if keys.len() == 1 {
        if let Some((_, tier)) = official
            .iter()
            .find(|(id, _)| matches!(keys.get(*id), Some(WeightsSource::Dir(_))))
        {
            return Ok(*tier);
        }
    }
    Err(Error::Unsupported(
        "Ideogram 4.6 requires both affine tier component directories or exactly one official format snapshot directory".into(),
    ))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ComponentFiles {
    pub(crate) dir: PathBuf,
    pub(crate) paths: Vec<ResolvedShardPath>,
}

impl ComponentFiles {
    pub(crate) fn canonical_paths(&self) -> Vec<PathBuf> {
        self.paths
            .iter()
            .map(|path| path.canonical_path.clone())
            .collect()
    }

    pub(crate) fn lexical_paths(&self) -> Vec<PathBuf> {
        self.paths
            .iter()
            .map(|path| path.loader_path.clone())
            .collect()
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct DevWeights {
    pub(crate) tier: DevTier,
    pub(crate) transformer: ComponentFiles,
    pub(crate) text_encoder: ComponentFiles,
    pub(crate) vae: ComponentFiles,
    pub(crate) metadata: Vec<PathBuf>,
    pub(crate) expected: BTreeMap<PathBuf, FileIdentity>,
    pub(crate) pack_pins: BTreeMap<PathBuf, PinnedWeightsFile>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct FileIdentity {
    pub(crate) bytes: u64,
    pub(crate) sha256: String,
}

impl FileIdentity {
    fn new(bytes: u64, sha256: &str) -> Self {
        Self {
            bytes,
            sha256: sha256.to_owned(),
        }
    }
}

impl DevWeights {
    /// The base root stays the pinned BF16 companion snapshot for its tokenizer and optional
    /// Magic Prompt. Only the selected model components enter this receipt.
    pub(crate) fn resolve(spec: &LoadSpec, companion: &Path, tier: DevTier) -> Result<Self> {
        let mut expected = BTreeMap::new();
        let mut pack_pins = BTreeMap::new();
        let mut metadata = Vec::new();
        let tokenizer = "tokenizer/tokenizer.json";
        let companion_roots = snapshot_shard_roots(companion)?;
        metadata.push(bound_file(companion, tokenizer, &companion_roots)?.loader_path);
        if tier != DevTier::Bf16 {
            add_shared(&mut expected, companion, tokenizer)?;
        }
        let (transformer, text_encoder, vae) = match tier {
            DevTier::Bf16 => (
                diffusers(
                    companion,
                    "transformer",
                    "diffusion_pytorch_model",
                    &mut metadata,
                )?,
                diffusers(companion, "text_encoder", "model", &mut metadata)?,
                diffusers(companion, "vae", "diffusion_pytorch_model", &mut metadata)?,
            ),
            DevTier::Affine(affine) => {
                let dit_dir = named_dir(spec, AffineComponent::Transformer.id())?;
                let text_dir = named_dir(spec, AffineComponent::TextEncoder.id())?;
                let pack_root = validate_affine_roots(dit_dir, text_dir, affine)?;
                let manifest = bound_file(
                    &pack_root,
                    PACK_MANIFEST,
                    &snapshot_shard_roots(&pack_root)?,
                )?;
                let seal = pin_pack_metadata(spec, &manifest)?;
                let digest = sealed_digest(&seal)?;
                let contents = seal.read_unchanged(read_metadata)?;
                validate_manifest(&contents, affine)?;
                expected.insert(
                    manifest.loader_path.clone(),
                    FileIdentity::new(
                        std::fs::metadata(&manifest.canonical_path)?.len(),
                        &super::hex_lower(&digest),
                    ),
                );
                pack_pins.insert(manifest.loader_path.clone(), seal);
                metadata.push(manifest.loader_path);
                for relative in [NOTICE_FILE, LICENSE_FILE] {
                    let bound =
                        bound_file(&pack_root, relative, &snapshot_shard_roots(&pack_root)?)?;
                    add_manifest_file(&pack_root, &contents, &bound.loader_path, &mut expected)?;
                    pack_pins.insert(bound.loader_path.clone(), pin_pack_metadata(spec, &bound)?);
                    metadata.push(bound.loader_path);
                }
                let dit = affine_component(
                    dit_dir,
                    AffineComponent::Transformer,
                    affine,
                    &pack_root,
                    &contents,
                    &mut metadata,
                    &mut expected,
                )?;
                let text = affine_component(
                    text_dir,
                    AffineComponent::TextEncoder,
                    affine,
                    &pack_root,
                    &contents,
                    &mut metadata,
                    &mut expected,
                )?;
                let vae = diffusers(companion, "vae", "diffusion_pytorch_model", &mut metadata)?;
                for relative in ["vae/config.json", "vae/diffusion_pytorch_model.safetensors"] {
                    add_shared(&mut expected, companion, relative)?;
                }
                (dit, text, vae)
            }
            official => {
                let (id, repo, revision, files) = official_source(official);
                let snapshot = named_dir(spec, id)?;
                let snapshot = snapshot.as_path();
                bind_snapshot_path(snapshot, "ideogram-ai", repo, revision)?;
                for (relative, bytes, sha256) in files {
                    expected.insert(snapshot.join(relative), FileIdentity::new(*bytes, sha256));
                }
                if official == DevTier::ConvRot {
                    (
                        single_file(
                            snapshot,
                            "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
                        )?,
                        single_file(
                            snapshot,
                            "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
                        )?,
                        single_file(snapshot, "vae/flux2-vae.safetensors")?,
                    )
                } else {
                    (
                        diffusers(
                            snapshot,
                            "transformer",
                            "diffusion_pytorch_model",
                            &mut metadata,
                        )?,
                        diffusers(snapshot, "text_encoder", "model", &mut metadata)?,
                        diffusers(snapshot, "vae", "diffusion_pytorch_model", &mut metadata)?,
                    )
                }
            }
        };
        let weights = Self {
            tier,
            transformer,
            text_encoder,
            vae,
            metadata,
            expected,
            pack_pins,
        };
        let files = weights.files();
        if tier != DevTier::Bf16
            && (files.len() != weights.expected.len()
                || files
                    .iter()
                    .any(|path| !weights.expected.contains_key(path)))
        {
            return Err(Error::Unsupported(
                "Ideogram 4.6 selected files include an undeclared shard or metadata file".into(),
            ));
        }
        Ok(weights)
    }

    pub(crate) fn files(&self) -> Vec<PathBuf> {
        self.metadata
            .iter()
            .cloned()
            .chain(self.transformer.lexical_paths())
            .chain(self.text_encoder.lexical_paths())
            .chain(self.vae.lexical_paths())
            .collect()
    }
}

fn named_dir(spec: &LoadSpec, id: &str) -> Result<PathBuf> {
    if let Some(WeightsSource::Dir(path)) = spec.components.get(id) {
        return Ok(std::path::absolute(path)?);
    }
    Err(Error::Msg(format!(
        "Ideogram 4.6 requires directory component {id}"
    )))
}

fn bound_file(root: &Path, relative: &str, allowed: &[PathBuf]) -> Result<ResolvedShardPath> {
    let loader_path = root.join(relative);
    let canonical_path = std::fs::canonicalize(&loader_path).map_err(|error| {
        Error::Msg(format!(
            "Install the Ideogram 4.6 asset {}: {error}",
            loader_path.display()
        ))
    })?;
    if !canonical_path.is_file() || !allowed.iter().any(|root| canonical_path.starts_with(root)) {
        return Err(Error::Unsupported(format!(
            "Ideogram 4.6 file {} escapes its snapshot",
            loader_path.display()
        )));
    }
    Ok(ResolvedShardPath {
        loader_path,
        canonical_path,
    })
}

fn single_file(root: &Path, relative: &str) -> Result<ComponentFiles> {
    let bind = bound_file(root, relative, &snapshot_shard_roots(root)?)?;
    let dir = bind
        .loader_path
        .parent()
        .expect("fixed component path")
        .to_path_buf();
    Ok(ComponentFiles {
        dir,
        paths: vec![bind],
    })
}

fn diffusers(
    root: &Path,
    component: &str,
    stem: &str,
    metadata: &mut Vec<PathBuf>,
) -> Result<ComponentFiles> {
    let roots = snapshot_shard_roots(root)?;
    let dir = root.join(component);
    let config_name = format!("{component}/config.json");
    if root.join(&config_name).try_exists()? {
        metadata.push(bound_file(root, &config_name, &roots)?.loader_path);
    }
    let index = format!("{stem}.safetensors.index.json");
    let paths = match candle_gen::gen_core::safetensors_shards::resolve_indexed_safetensors_shards(
        &dir, &index, &roots,
    )? {
        Some(shards) => {
            metadata.push(bound_file(root, &format!("{component}/{index}"), &roots)?.loader_path);
            shards
        }
        None if component != "transformer" => {
            vec![bound_file(
                root,
                &format!("{component}/{stem}.safetensors"),
                &roots,
            )?]
        }
        None => {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 requires {} in {}",
                index,
                dir.display()
            )))
        }
    };
    Ok(ComponentFiles { dir, paths })
}

fn add_shared(
    expected: &mut BTreeMap<PathBuf, FileIdentity>,
    root: &Path,
    relative: &str,
) -> Result<()> {
    let file = SHARED_SOURCE_FILES
        .iter()
        .find(|file| file.path == relative)
        .ok_or_else(|| {
            Error::Msg(format!(
                "unrecognized Ideogram 4.6 BF16 companion file {relative}"
            ))
        })?;
    expected.insert(
        root.join(relative),
        FileIdentity::new(file.size, file.sha256),
    );
    Ok(())
}

fn validate_affine_roots(dit: PathBuf, text: PathBuf, tier: AffineTier) -> Result<PathBuf> {
    let leaf = |part| tier.component_subdir(part);
    if !dit.ends_with(leaf(AffineComponent::Transformer))
        || !text.ends_with(leaf(AffineComponent::TextEncoder))
        || dit.parent() != text.parent()
    {
        return Err(Error::Unsupported(
            "Ideogram 4.6 affine components must come from one selected tier directory".into(),
        ));
    }
    let root = dit
        .parent()
        .and_then(Path::parent)
        .ok_or_else(|| Error::Msg("Ideogram 4.6 affine component has no pack snapshot".into()))?;
    for dir in [&dit, &text] {
        validate_identity_components(dir, 3, gen_core_family::ideogram_4_6::MODEL_ID)?;
    }
    let canonical = std::fs::canonicalize(root)?;
    if std::fs::canonicalize(&dit)? != canonical.join(leaf(AffineComponent::Transformer))
        || std::fs::canonicalize(&text)? != canonical.join(leaf(AffineComponent::TextEncoder))
    {
        return Err(Error::Unsupported(
            "Ideogram 4.6 affine tier must use canonical component directories".into(),
        ));
    }
    Ok(root.to_owned())
}

fn validate_manifest(value: &Value, tier: AffineTier) -> Result<()> {
    if value["schema"].as_u64() != Some(1)
        || value["model"].as_str() != Some(gen_core_family::ideogram_4_6::MODEL_ID)
        || value["codec"].as_str() != Some("mlx_affine")
        || value["tier"].as_str() != Some(tier.label())
        || value["bits"].as_u64() != Some(tier.bits() as u64)
        || value["group_size"].as_u64() != Some(artifacts::AFFINE_GROUP_SIZE as u64)
        || value["source"]["repo"].as_str() != Some(BF16_SOURCE_REPO)
        || value["source"]["revision"].as_str() != Some(BF16_SOURCE_REVISION)
        || value["source"]["gated"].as_bool() != Some(true)
        || value["requires_license_acknowledgment"].as_bool() != Some(true)
    {
        return Err(Error::Unsupported(
            "Ideogram 4.6 affine manifest disagrees with the selected tier or pinned source".into(),
        ));
    }
    Ok(())
}

fn affine_component(
    dir: PathBuf,
    component: AffineComponent,
    tier: AffineTier,
    root: &Path,
    manifest: &Value,
    metadata: &mut Vec<PathBuf>,
    expected: &mut BTreeMap<PathBuf, FileIdentity>,
) -> Result<ComponentFiles> {
    let paths = artifacts::validate_component(tier, component, &dir)?;
    for path in &paths {
        add_manifest_file(root, manifest, &path.loader_path, expected)?;
    }
    for name in ["config.json", component.index_name()] {
        let path = dir.join(name);
        add_manifest_file(root, manifest, &path, expected)?;
        metadata.push(path);
    }
    Ok(ComponentFiles { dir, paths })
}

fn add_manifest_file(
    root: &Path,
    manifest: &Value,
    path: &Path,
    expected: &mut BTreeMap<PathBuf, FileIdentity>,
) -> Result<()> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| Error::Msg("Ideogram 4.6 affine member escapes the selected pack".into()))?
        .to_string_lossy()
        .replace('\\', "/");
    let entry = &manifest["files"][relative];
    let size = entry["size"].as_u64().filter(|size| *size > 0);
    let sha = entry["sha256"]
        .as_str()
        .filter(|sha| sha.len() == 64 && sha.bytes().all(|byte| byte.is_ascii_hexdigit()));
    let (Some(size), Some(sha)) = (size, sha) else {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 affine manifest lacks an exact file identity for {}",
            path.display()
        )));
    };
    expected.insert(path.to_owned(), FileIdentity::new(size, sha));
    Ok(())
}

/// The manifest and notices are exact sidecars of the two explicitly selected component
/// directories. They need their own tokens when the caller's inventory stops at those directories.
fn pin_pack_metadata(spec: &LoadSpec, file: &ResolvedShardPath) -> Result<PinnedWeightsFile> {
    let source_pin = match spec.source_inventory() {
        Some(inventory) => inventory.member_pin(&file.loader_path)?,
        None => None,
    };
    let pin = match source_pin.or_else(|| spec.prepared_file_pins().get(&file.loader_path)) {
        Some(pin) => pin.clone(),
        None => PinnedWeightsFile::pin(&file.loader_path)?,
    };
    if pin.canonical_target_path() != file.canonical_path.as_path() {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 pack metadata moved during binding: {}",
            file.loader_path.display()
        )));
    }
    Ok(pin)
}

fn read_metadata(path: &Path) -> Result<Value> {
    if std::fs::metadata(path)?.len() > 2 * 1024 * 1024 {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 manifest exceeds 2 MiB: {}",
            path.display()
        )));
    }
    serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))
}

type PinnedAsset = (&'static str, u64, &'static str);

fn official_source(
    tier: DevTier,
) -> (
    &'static str,
    &'static str,
    &'static str,
    &'static [PinnedAsset],
) {
    match tier {
        DevTier::Fp8 => (
            FP8_SNAPSHOT,
            "Ideogram-4.6-dev-fp8",
            "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72",
            FP8_FILES,
        ),
        DevTier::Nf4 => (
            NF4_SNAPSHOT,
            "Ideogram-4.6-dev-nf4",
            "9de727a4a8b9a99fc1af7cabea5eeef5e132f1bf",
            NF4_FILES,
        ),
        DevTier::ConvRot => (
            CONVROT_SNAPSHOT,
            "Ideogram-4.6-dev-Comfy",
            "d93b2476272e07ca999f8931ed950b7d8691c2ac",
            CONVROT_FILES,
        ),
        _ => unreachable!("official_source called only for publisher formats"),
    }
}

const FP8_FILES: &[PinnedAsset] = &[
    (
        "text_encoder/config.json",
        1571,
        "1f989f6e502d370fdbfd8e6a28de2cb576492517fd633438f33ca8f43b0c5e17",
    ),
    (
        "text_encoder/model-00001-of-00002.safetensors",
        4964158768,
        "23ecce8f640b09052a8d640fa250236570b74181081f7e5bf2a7783d31eb4a78",
    ),
    (
        "text_encoder/model-00002-of-00002.safetensors",
        3815117688,
        "ff859883de7620e8ce92a5980e3b94551cdb0e243c9ac7d8a348fe3bd337921d",
    ),
    (
        "text_encoder/model.safetensors.index.json",
        97352,
        "40ec9e0251e35b5b0057b7efaf776f069d907d6b61afdee9081383bcdc63ed43",
    ),
    (
        "transformer/config.json",
        391,
        "ec2b29939ff55053e00c460fd966575230d39ebc109a8d37d3d4be2ee784f065",
    ),
    (
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        4946215936,
        "c884e0212c7f6dc20b064ad742fd95f9d75e35abae9e25176a3d8e3644954767",
    ),
    (
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        4345982352,
        "a7bc52c8d5322e411ad56e0d6b36e08724049db40e00e201f96ec6b3ad434dfd",
    ),
    (
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        63466,
        "e0e44dd348d17f0b928a107a95666092cb6c86d1b3bac5a904510be54ff2902d",
    ),
    (
        "vae/config.json",
        808,
        "4835cc89ed8330dcfbbee14b9a991ad473bea45fda423600cb41bcb710ea4061",
    ),
    (
        "vae/diffusion_pytorch_model.safetensors",
        168121390,
        "ddb597247f1b1bf54d91d11303054fa8b05debe74018597b466fd36305d7ceaa",
    ),
];

const NF4_FILES: &[PinnedAsset] = &[
    (
        "text_encoder/config.json",
        2106,
        "36542bc8a8e069aff05951a49340f3cd2169d83a32ef8f003eccd4673c1c5a9f",
    ),
    (
        "text_encoder/model-00001-of-00002.safetensors",
        4991981264,
        "7a30e3b0ffee891b2bf9dd1b282c672a4f301ab8d568c52d69675466bea8eba5",
    ),
    (
        "text_encoder/model-00002-of-00002.safetensors",
        491811508,
        "65e26e1eaee789b482099a9a2f04dccc74e1e589614af37fea5e63133424f8aa",
    ),
    (
        "text_encoder/model.safetensors.index.json",
        176355,
        "897f04fd47ddcc95b00023acb3b3217abd2bfaa610c1f98c068378544046883c",
    ),
    (
        "transformer/config.json",
        391,
        "ec2b29939ff55053e00c460fd966575230d39ebc109a8d37d3d4be2ee784f065",
    ),
    (
        "transformer/diffusion_pytorch_model-00001-of-00002.safetensors",
        4982693448,
        "3ee814ff6ce41099e6604ebc30517be84e166dedfa3255d9b0a016b6b417e256",
    ),
    (
        "transformer/diffusion_pytorch_model-00002-of-00002.safetensors",
        701590206,
        "1b9de62e7ee3999ebefcaa540a158cc6e24107e72a822ea3910a9d041ab3f44c",
    ),
    (
        "transformer/diffusion_pytorch_model.safetensors.index.json",
        100158,
        "849026bfa6e43f107ceb9b180ab2000297aeeb067804d31a456e2e3ce920bf6e",
    ),
    (
        "vae/config.json",
        808,
        "4835cc89ed8330dcfbbee14b9a991ad473bea45fda423600cb41bcb710ea4061",
    ),
    (
        "vae/diffusion_pytorch_model.safetensors",
        168121390,
        "ddb597247f1b1bf54d91d11303054fa8b05debe74018597b466fd36305d7ceaa",
    ),
];

const CONVROT_FILES: &[PinnedAsset] = &[
    (
        "diffusion_models/ideogram_4.6_int8_convrot.safetensors",
        9588217306,
        "065b12b2ccd96cf7a79a89d8bb8bd932e7fd756b24ed249c980d1a712042d5af",
    ),
    (
        "text_encoders/qwen3vl_8b_int8_convrot.safetensors",
        9350798360,
        "8bfd0f6e12abf2d2d697ecc888e5e90b0d6741d6708f05799f53afa560452e8f",
    ),
    (
        "vae/flux2-vae.safetensors",
        336211292,
        "868fe7b343cc8f3a19dbcfcafbc3d5f888802be3f89bd81b65b3621a066ce8f3",
    ),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selection_requires_one_exact_artifact_path_group() {
        let mut spec = LoadSpec::new(WeightsSource::Dir(PathBuf::from("bf16")));
        assert_eq!(selected_tier(&spec).unwrap(), DevTier::Bf16);
        spec.quantize = Some(Quant::Q4);
        assert!(selected_tier(&spec).is_err());
        spec.components
            .insert("transformer".into(), WeightsSource::Dir("dit".into()));
        assert!(selected_tier(&spec).is_err());
        spec.components
            .insert("text_encoder".into(), WeightsSource::Dir("text".into()));
        assert_eq!(
            selected_tier(&spec).unwrap(),
            DevTier::Affine(AffineTier::Q4)
        );
        spec.components
            .insert(FP8_SNAPSHOT.into(), WeightsSource::Dir("fp8".into()));
        assert!(selected_tier(&spec).is_err());
        spec.quantize = None;
        assert!(selected_tier(&spec).is_err());
        spec.components.retain(|key, _| key == FP8_SNAPSHOT);
        assert_eq!(selected_tier(&spec).unwrap(), DevTier::Fp8);
        spec.components
            .insert(NF4_SNAPSHOT.into(), WeightsSource::Dir("nf4".into()));
        assert!(selected_tier(&spec).is_err());
        spec.components.clear();
        spec.components.insert(
            FP8_SNAPSHOT.to_uppercase(),
            WeightsSource::Dir("fp8".into()),
        );
        assert!(selected_tier(&spec).is_err());
        assert!(DevTier::Fp8.validate_device(&Device::Cpu).is_err());
        assert!(DevTier::Nf4.validate_device(&Device::Cpu).is_err());
        assert!(DevTier::ConvRot.validate_device(&Device::Cpu).is_err());
        assert!(DevTier::Affine(AffineTier::Q4)
            .validate_device(&Device::Cpu)
            .is_err());
        assert!(DevTier::Bf16.validate_device(&Device::Cpu).is_ok());
    }

    #[test]
    fn convrot_binds_only_selected_files_and_the_companion_tokenizer() -> Result<()> {
        let temp = tempfile::tempdir()?;
        let companion = temp.path().join("companion");
        std::fs::create_dir_all(companion.join("tokenizer"))?;
        std::fs::write(companion.join("tokenizer/tokenizer.json"), b"{}")?;
        let (_, repo, revision, expected) = official_source(DevTier::ConvRot);
        let root = temp.path().join(repo).join(revision);
        for (path, _, _) in expected {
            let path = root.join(path);
            std::fs::create_dir_all(path.parent().unwrap())?;
            std::fs::write(path, b"fixture")?;
        }
        let mut spec = LoadSpec::new(WeightsSource::Dir(companion.clone()))
            .with_component(CONVROT_SNAPSHOT, WeightsSource::Dir(root.clone()));
        let closure = DevWeights::resolve(&spec, &companion, selected_tier(&spec)?)?;
        assert_eq!(closure.files().len(), 4);
        assert!(closure
            .files()
            .iter()
            .all(|path| path.starts_with(&root)
                || path == &companion.join("tokenizer/tokenizer.json")));
        // Resolve requires no base DiT/TE. Capture will separately check the actual digests.
        assert!(!companion.join("transformer").exists());
        assert!(!companion.join("text_encoder").exists());
        spec.components.insert(
            CONVROT_SNAPSHOT.into(),
            WeightsSource::Dir(root.with_file_name("wrong")),
        );
        assert!(DevWeights::resolve(&spec, &companion, DevTier::ConvRot).is_err());
        Ok(())
    }
}
