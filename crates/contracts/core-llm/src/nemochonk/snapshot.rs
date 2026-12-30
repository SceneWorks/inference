//! Verify publisher identity and physical tensor boundaries before a backend
//! maps or allocates any weights. A file name or Hub cache path alone proves
//! neither the revision nor the bytes.

use super::config::{Config, REPOSITORY, REVISION};
use crate::adapter::{peft, verified_seal};
use crate::{Error, LoadSpec, Result, SourceSeal, WeightsSource};
use serde::Deserialize;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::OnceLock;

mod headers;
#[cfg(test)]
mod tests;

const PARAMS: &str = "params.json";
const INDEX: &str = "consolidated.safetensors.index.json";

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileSpec {
    pub name: String,
    pub size: u64,
    pub sha256: String,
    /// JSON length excluding the eight-byte little-endian length prefix.
    pub header_size: Option<u64>,
    pub header_sha256: Option<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub repository: String,
    pub revision: String,
    pub shards: Vec<FileSpec>,
    pub sidecars: Vec<FileSpec>,
}

/// Shard hashes and sizes come from the pinned Hub LFS objects. Sidecar hashes
/// and header hashes cover the exact bytes, including trailing whitespace.
pub fn manifest() -> &'static Manifest {
    static PIN: OnceLock<Manifest> = OnceLock::new();
    PIN.get_or_init(|| {
        serde_json::from_str(include_str!("snapshot/manifest.json")).expect("NemoChonk manifest")
    })
}

/// Retain through mapping and recheck before publishing the loaded model.
#[derive(Debug)]
pub struct Snapshot {
    config: Config,
    seals: Vec<SourceSeal>,
}

impl Snapshot {
    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn seals(&self) -> &[SourceSeal] {
        &self.seals
    }

    pub fn shards(&self) -> impl Iterator<Item = &Path> {
        self.seals[manifest().sidecars.len()..]
            .iter()
            .map(SourceSeal::loader_path)
    }

    pub fn ensure_unchanged(&self) -> Result<()> {
        self.seals.iter().try_for_each(SourceSeal::ensure_unchanged)
    }
}

fn check_directory(root: &Path, pin: &Manifest) -> Result<()> {
    if let Some((repo, revision)) = peft::hub_identity(root) {
        if repo != REPOSITORY || revision != REVISION {
            return Err(Error::Load("foreign NemoChonk Hub snapshot".into()));
        }
    }
    for item in fs::read_dir(root)? {
        let name = item?.file_name();
        let name = name.to_string_lossy();
        if (name.ends_with(".safetensors") || name.ends_with(".safetensors.index.json"))
            && !pin
                .shards
                .iter()
                .chain(&pin.sidecars)
                .any(|f| f.name == name)
        {
            return Err(Error::Load(format!("unexpected NemoChonk file {name}")));
        }
    }
    for spec in pin.sidecars.iter().chain(&pin.shards) {
        let meta = fs::metadata(root.join(&spec.name))?;
        if !meta.is_file() || meta.len() != spec.size {
            return Err(Error::Load(format!(
                "invalid NemoChonk file size for {}",
                spec.name
            )));
        }
    }
    Ok(())
}

fn seal(root: &Path, spec: &FileSpec, load: &LoadSpec) -> Result<SourceSeal> {
    let seal = verified_seal(&root.join(&spec.name), Some(load))?;
    if seal.require_content_sha256_hex()? != spec.sha256 {
        return Err(Error::Load(format!(
            "wrong NemoChonk digest for {}",
            spec.name
        )));
    }
    Ok(seal)
}

/// Validate an offline copy by its contents. Providers should keep the seals
/// returned by [`verify`] across subsequent shard reads.
pub fn validate(root: &Path) -> Result<Config> {
    let load = LoadSpec::from_weights_source(WeightsSource::Dir(root.to_owned()));
    Ok(verify(&load)?.config)
}

/// Select the strict Nano loader without opening any weight file. Hub
/// identity routes incomplete and foreign revisions to the same verifier.
/// For a relocated snapshot only publisher parameters identify this family.
/// Every candidate still requires [`verify`] before backend allocation.
pub fn candidate(spec: &LoadSpec) -> bool {
    let root = spec.source_path();
    if !root.is_dir() {
        return false;
    }
    if peft::hub_identity(root).is_some_and(|(repo, _)| repo == REPOSITORY) {
        return true;
    }
    // The pinned file is 3,908 bytes. Bound the actual read as well as the
    // metadata probe in case something replaces the file between them.
    const LIMIT: u64 = 64 * 1024;
    let path = root.join(PARAMS);
    if !fs::metadata(&path).is_ok_and(|m| m.is_file() && m.len() <= LIMIT) {
        return false;
    }
    let Ok(file) = fs::File::open(path) else {
        return false;
    };
    let mut bytes = Vec::new();
    if file.take(LIMIT + 1).read_to_end(&mut bytes).is_err() || bytes.len() as u64 > LIMIT {
        return false;
    }
    serde_json::from_slice(&bytes).is_ok_and(|value| Config::recognizes(&value))
}

pub fn verify(load: &LoadSpec) -> Result<Snapshot> {
    load.verify_source_pins()?;
    if load.quantize.is_some() {
        return Err(Error::Unsupported(
            "NemoChonk requires the publisher's mixed precision".into(),
        ));
    }
    let root = load.source_path();
    let pin = manifest();
    check_directory(root, pin)?;
    let mut seals = Vec::new();
    for file in &pin.sidecars {
        seals.push(seal(root, file, load)?);
    }
    let read = |name: &str| {
        let file = seals
            .iter()
            .find(|s| s.loader_path().ends_with(name))
            .ok_or_else(|| Error::Load(format!("missing NemoChonk {name}")))?;
        file.read_unchanged(load.cancel.as_ref(), |path| Ok(fs::read(path)?))
    };
    let config = Config::parse(&read(PARAMS)?)?;
    let index = read(INDEX)?;
    headers::validate(root, &config, &index, &pin.shards, load)?;
    // Only stream large files once all four headers agree with the index.
    for file in &pin.shards {
        seals.push(seal(root, file, load)?);
    }
    let snapshot = Snapshot { config, seals };
    load.verify_source_pins()?;
    check_directory(root, pin)?;
    snapshot.ensure_unchanged()?;
    Ok(snapshot)
}
