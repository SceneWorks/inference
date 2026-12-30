use super::super::config::TensorSpec;
use super::{Config, Error, FileSpec, LoadSpec, Path, Result};
use crate::adapter::peft::check_unique;
use serde::Deserialize;
use std::{collections::BTreeMap, fs::File, io::Read};

#[cfg(test)]
mod tests;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Index {
    metadata: Metadata,
    weight_map: BTreeMap<String, String>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Metadata {
    total_size: u64,
}

// The shared adapter header reader admits only floating point PEFT tensors.
// Here packed U8 is legal only for the exact expert and scale names.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Entry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

fn parse<T: serde::de::DeserializeOwned>(raw: &[u8]) -> Result<T> {
    let json = std::str::from_utf8(raw).map_err(|e| Error::Load(e.to_string()))?;
    check_unique(json)?;
    serde_json::from_str(json).map_err(|e| Error::Load(e.to_string()))
}

fn read_header(path: &Path, file: &FileSpec) -> Result<BTreeMap<String, Entry>> {
    let mut input = File::open(path)?;
    let mut prefix = [0; 8];
    input.read_exact(&mut prefix)?;
    let size = u64::from_le_bytes(prefix);
    if Some(size) != file.header_size || input.metadata()?.len() != file.size {
        return Err(Error::Load(format!(
            "wrong header or shard length for {}",
            file.name
        )));
    }
    let mut bytes = vec![0; size as usize];
    input.read_exact(&mut bytes)?;
    let hash = crate::sha256_bytes_hex(&bytes);
    if file.header_sha256.as_ref() != Some(&hash) {
        return Err(Error::Load(format!(
            "unexpected safetensors header in {}",
            file.name
        )));
    }
    parse(&bytes)
}

fn check_shard(
    file: &FileSpec,
    entries: BTreeMap<String, Entry>,
    remaining: &mut BTreeMap<String, String>,
    expected: &BTreeMap<String, TensorSpec>,
) -> Result<u64> {
    let mut spans = Vec::with_capacity(entries.len());
    for (name, entry) in entries {
        if remaining.remove(&name).as_deref() != Some(file.name.as_str()) {
            return Err(Error::Load(format!(
                "unindexed, duplicated or misplaced tensor {name}"
            )));
        }
        let spec = expected
            .get(&name)
            .ok_or_else(|| Error::Load(format!("foreign tensor {name}")))?;
        if spec.dtype != entry.dtype || spec.shape != entry.shape {
            return Err(Error::Load(format!(
                "incorrect dtype or dimensions for {name}"
            )));
        }
        // All dimensions come from the finite, trusted family geometry here.
        let width = match spec.dtype {
            "BF16" => 2,
            "F32" => 4,
            "U8" => 1,
            _ => return Err(Error::Load(format!("unsupported storage for {name}"))),
        };
        let size = width * spec.shape.iter().map(|&d| d as u64).product::<u64>();
        let [start, end] = entry.data_offsets;
        if start.checked_add(size) != Some(end) {
            return Err(Error::Load(format!("invalid byte span for {name}")));
        }
        spans.push((start, end));
    }
    spans.sort_unstable();
    let mut cursor = 0;
    for (start, end) in spans {
        if start != cursor {
            return Err(Error::Load(format!("gap or overlap in {}", file.name)));
        }
        cursor = end;
    }
    if cursor
        .checked_add(8)
        .and_then(|payload| file.size.checked_sub(payload))
        != file.header_size
    {
        return Err(Error::Load(format!(
            "incorrect payload length in {}",
            file.name
        )));
    }
    Ok(cursor)
}

pub(super) fn validate(
    root: &Path,
    config: &Config,
    index: &[u8],
    shards: &[FileSpec],
    load: &LoadSpec,
) -> Result<()> {
    let Index {
        metadata,
        mut weight_map,
    } = parse(index)?;
    let expected = config.tensors();
    if weight_map.keys().ne(expected.keys())
        || weight_map
            .values()
            .any(|name| !shards.iter().any(|shard| shard.name == *name))
    {
        return Err(Error::Load(
            "NemoChonk weight map differs from the required inventory".into(),
        ));
    }
    let mut total = 0;
    for file in shards {
        load.check_canceled()?;
        let header = read_header(&root.join(&file.name), file)?;
        total += check_shard(file, header, &mut weight_map, &expected)?;
    }
    if !weight_map.is_empty() || total != metadata.total_size {
        return Err(Error::Load(
            "incomplete NemoChonk tensor index or incorrect total_size".into(),
        ));
    }
    Ok(())
}
