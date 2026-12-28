//! A snapshot is admitted by its actual config, index, sidecars and all shard
//! bytes. Neither a Hub-shaped path nor a producer record is an attestation.
use super::*;
use crate::SourceSeal;

const CONFIG: &str = "config.json";
const INDEX: &str = "model.safetensors.index.json";
const RECEIPT: &str = "SOURCE_REVISION.json";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Variant {
    Bf16,
    Int4,
    Nvfp4,
    MlxQ8,
    CandleQ8,
}

impl Variant {
    pub const fn origin(self) -> Tier {
        match self {
            Self::Bf16 | Self::MlxQ8 | Self::CandleQ8 => Tier::Bf16,
            Self::Int4 => Tier::Int4,
            Self::Nvfp4 => Tier::Nvfp4,
        }
    }

    fn q8_backend(self) -> Option<&'static str> {
        match self {
            Self::MlxQ8 => Some("mlx"),
            Self::CandleQ8 => Some("candle"),
            _ => None,
        }
    }

    /// Largest pinned safetensors shard, without opening checkpoint bytes.
    /// Native staged trainers can account for simultaneous source mappings
    /// separately from the decoded tensor payload.
    pub fn largest_weight_shard_bytes(self) -> Result<u64> {
        self.build()?
            .files
            .iter()
            .filter(|file| file.path.ends_with(".safetensors"))
            .map(|file| file.size)
            .max()
            .filter(|&bytes| bytes > 0)
            .ok_or_else(|| Error::Load("missing pinned Glimmer weight shards".into()))
    }

    pub(super) fn build(self) -> Result<&'static Build> {
        OFFICIAL
            .builds
            .iter()
            .find(|b| b.build == self)
            .ok_or_else(|| Error::Unsupported(format!("no pinned Glimmer {self:?} build")))
    }
}

#[derive(Deserialize)]
struct Manifest {
    builds: Vec<Build>,
}

#[derive(Deserialize)]
pub(super) struct Build {
    build: Variant,
    repository: String,
    revision: String,
    files: Vec<BuildFile>,
    #[serde(default)]
    pub(super) reference_adapter_digest: Option<String>,
}

#[derive(Deserialize)]
struct BuildFile {
    size: u64,
    path: String,
    sha256: String,
}

static OFFICIAL: LazyLock<Manifest> = LazyLock::new(|| {
    serde_json::from_str(include_str!(
        "../../../../../../release/glimmer-official-manifest.json"
    ))
    .expect("checked-in Glimmer manifest must parse")
});

/// An immutable, content-verified base. Retain it through loading, use only
/// shards() to open weight files, and check ensure_unchanged() after reads.
#[derive(Clone, Debug)]
pub struct Base {
    variant: Variant,
    repository: String,
    revision: String,
    config_sha256: String,
    seals: Vec<SourceSeal>,
    pub(super) adapter: Option<[SourceSeal; 2]>,
}

impl Base {
    pub fn variant(&self) -> Variant {
        self.variant
    }
    pub fn origin(&self) -> Tier {
        self.variant.origin()
    }
    pub fn repository(&self) -> &str {
        &self.repository
    }
    pub fn revision(&self) -> &str {
        &self.revision
    }
    pub fn config_sha256(&self) -> &str {
        &self.config_sha256
    }
    pub fn seals(&self) -> &[SourceSeal] {
        &self.seals
    }
    pub(crate) fn sidecar(&self, name: &str) -> Result<&SourceSeal> {
        self.seals()
            .iter()
            .find(|seal| seal.loader_path().file_name() == Some(name.as_ref()))
            .ok_or_else(|| Error::Load(format!("missing Glimmer {name}")))
    }
    pub(crate) fn metadata(&self, name: &str) -> Result<Value> {
        serde_json::from_slice(&std::fs::read(self.sidecar(name)?.loader_path())?)
            .map_err(|_| Error::Load(format!("invalid Glimmer {name}")))
    }
    pub fn shards(&self) -> impl Iterator<Item = &Path> {
        self.seals
            .iter()
            .map(SourceSeal::loader_path)
            .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
    }
    pub fn ensure_unchanged(&self) -> Result<()> {
        self.seals
            .iter()
            .chain(self.adapter.iter().flatten())
            .try_for_each(SourceSeal::ensure_unchanged)
    }
    pub(super) fn add_adapter(&mut self, files: [SourceSeal; 2]) -> Result<()> {
        self.adapter = Some(files);
        self.ensure_unchanged()
    }
}

impl Build {
    pub(super) fn digest(&self, name: &str) -> Result<&str> {
        self.files
            .iter()
            .find(|f| f.path == name)
            .map(|f| f.sha256.as_str())
            .ok_or_else(|| Error::Load(format!("missing Glimmer manifest file {name}")))
    }

    fn verify_origin(&self, folder: &Path) -> Result<()> {
        let origin = self.build.origin();
        if let Some((repo, revision)) = peft::hub_identity(folder) {
            if repo != self.repository || revision != self.revision {
                return Err(Error::Load("foreign Glimmer Hub snapshot".into()));
            }
        }
        if let Some(backend) = self.build.q8_backend() {
            let source = Variant::Bf16.build()?;
            let bytes = std::fs::read(folder.join(RECEIPT))?;
            if format!("{:x}", Sha256::digest(&bytes)) != self.digest(RECEIPT)? {
                return Err(Error::Load("foreign Glimmer Q8 receipt".into()));
            }
            let record: Value =
                serde_json::from_slice(&bytes).map_err(|e| Error::Load(e.to_string()))?;
            for (name, expected) in [
                ("source_repo", origin.repository()),
                ("source_revision", origin.revision()),
                ("source_config_sha256", source.digest(CONFIG)?),
                ("source_index_sha256", source.digest(INDEX)?),
                ("tier", "q8"),
                ("backend", backend),
            ] {
                if record[name] != expected {
                    return Err(Error::Load(format!("inconsistent Glimmer Q8 {name}")));
                }
            }
        } else if self.repository != origin.repository() || self.revision != origin.revision() {
            return Err(Error::Load("inconsistent Glimmer publisher build".into()));
        }
        for &(name, expected) in origin.sidecars() {
            if self.digest(name)? != expected {
                return Err(Error::Load(format!("incorrect Glimmer sidecar {name}")));
            }
        }
        Ok(())
    }

    pub(super) fn verify(&self, load: &LoadSpec) -> Result<Base> {
        load.verify_source_pins()?;
        reject_quantized_adapter_load(load.quantize)?;
        let config = resolve_base_config_path_for(load.source_path())?;
        let folder = config.parent().unwrap_or(Path::new("."));
        let config_sha256 = self.digest(CONFIG)?.to_owned();
        self.digest(INDEX)?;
        let mut files = BTreeSet::new();
        for f in &self.files {
            if !files.insert(f.path.as_str())
                || Path::new(&f.path).file_name() != Some(f.path.as_ref())
            {
                return Err(Error::Load("invalid Glimmer manifest path".into()));
            }
        }
        if !files.iter().any(|f| f.ends_with(".safetensors")) {
            return Err(Error::Load("no Glimmer weight shards".into()));
        }
        for item in std::fs::read_dir(folder)? {
            let name = item?.file_name();
            let name = name.to_string_lossy();
            if (name.ends_with(".safetensors")
                || name.ends_with(".safetensors.index.json")
                || name == RECEIPT)
                && !files.contains(name.as_ref())
            {
                return Err(Error::Load(format!("unexpected Glimmer file {name}")));
            }
        }
        // Reject metadata mismatches before streaming large shards.
        let mut seals = Vec::new();
        for shard in [false, true] {
            for file in self
                .files
                .iter()
                .filter(|f| f.path.ends_with(".safetensors") == shard)
            {
                let path = folder.join(&file.path);
                let metadata = std::fs::metadata(&path)?;
                if !metadata.is_file() || metadata.len() != file.size {
                    return Err(Error::Load(format!(
                        "wrong Glimmer file size: {}",
                        path.display()
                    )));
                }
                let seal = verified_seal(&path, Some(load))?;
                if seal.require_content_sha256_hex()? != file.sha256 {
                    return Err(Error::Load(format!(
                        "wrong Glimmer file digest: {}",
                        path.display()
                    )));
                }
                seals.push(seal);
            }
            if !shard {
                self.verify_origin(folder)?;
            }
        }
        let base = Base {
            variant: self.build,
            repository: self.repository.clone(),
            revision: self.revision.clone(),
            config_sha256,
            seals,
            adapter: None,
        };
        load.verify_source_pins()?;
        base.ensure_unchanged()?;
        Ok(base)
    }
}

/// Verify a native base without attaching an adapter, including for BF16
/// training and ahead-of-load Q8 preparation.
pub fn verify_base(load: &LoadSpec, variant: Variant) -> Result<Base> {
    variant.build()?.verify(load)
}
