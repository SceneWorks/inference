//! Portable safetensors metadata. PEFT ignores string metadata and the normal
//! adapter digest covers it. Pair bytes are hashed under the publisher path:
//! relabeling two same-shaped experts or swapping data offsets is detectable.

use super::*;
use crate::training::SafetensorsWriteEntry;
use std::io::{Seek, SeekFrom};

fn invalid(reason: impl Into<String>) -> TrainingContractError {
    TrainingContractError::PeftExportFailed {
        reason: reason.into(),
    }
}

fn update(
    hasher: &mut Sha256,
    key: &str,
    dtype: SafetensorsDType,
    shape: &[usize],
    byte_count: u64,
    mut bytes: impl Read,
) -> std::result::Result<(), TrainingContractError> {
    let (module, role) = key
        .strip_prefix("base_model.model.")
        .and_then(|m| m.rsplit_once(".lora_"))
        .ok_or_else(|| invalid(format!("invalid Nano tensor {key}")))?;
    let t = targets()
        .get(module)
        .ok_or_else(|| invalid(format!("unknown Nano tensor {module}")))?;
    let mut contents = Sha256::new();
    let mut buffer = [0u8; 64 * 1024];
    let mut remaining = byte_count;
    while remaining != 0 {
        let n = remaining.min(buffer.len() as u64) as usize;
        let bytes_out = &mut buffer[..n];
        bytes
            .read_exact(bytes_out)
            .map_err(|e| invalid(e.to_string()))?;
        remaining -= n as u64;
        contents.update(&*bytes_out);
        let valid = match dtype {
            SafetensorsDType::F32 => bytes_out
                .chunks_exact(4)
                .all(|v| f32::from_le_bytes(v.try_into().unwrap()).is_finite()),
            SafetensorsDType::BF16 | SafetensorsDType::F16 => {
                let mask = if dtype == SafetensorsDType::BF16 {
                    0x7f80
                } else {
                    0x7c00
                };
                bytes_out
                    .chunks_exact(2)
                    .all(|v| u16::from_le_bytes(v.try_into().unwrap()) & mask != mask)
            }
        };
        if !valid {
            return Err(invalid(format!("nonfinite LoRA factor {key}")));
        }
    }
    // A sorted, length-unambiguous inventory of *logical* PEFT factors,
    // including expert identity and the physical base key and scale grid.
    let fields = (
        module,
        role,
        t.layer,
        t.expert,
        t.out_features,
        t.in_features,
        t.storage,
        &t.weight_key,
        t.physical_shape,
        &t.scale_key,
        t.scale_shape,
        dtype.as_str(),
        shape,
        format!("{:x}", contents.finalize()),
    );
    serde_json::to_writer(hasher, &fields).map_err(|e| invalid(e.to_string()))
}

fn metadata(config: &str, digest: Sha256) -> BTreeMap<String, String> {
    BTreeMap::from([
        (
            "nano.checkpoint_sha256".into(),
            crate::sha256_bytes_hex(include_bytes!("../../nemochonk/snapshot/manifest.json")),
        ),
        ("nano.params_sha256".into(), model::PARAMS_SHA256.into()),
        ("nano.tekken_sha256".into(), model::TEKKEN_SHA256.into()),
        ("nano.adapter_config_sha256".into(), config.into()),
        (
            "nano.factors_sha256".into(),
            format!("{:x}", digest.finalize()),
        ),
    ])
}

pub(crate) fn binding(
    config: &str,
    entries: &[SafetensorsWriteEntry],
) -> std::result::Result<BTreeMap<String, String>, TrainingContractError> {
    let mut ordered: Vec<_> = entries.iter().collect();
    ordered.sort_unstable_by_key(|entry| &entry.name);
    let mut digest = Sha256::new();
    for entry in ordered {
        update(
            &mut digest,
            &entry.name,
            entry.dtype,
            &entry.shape,
            entry.bytes.len() as u64,
            entry.bytes.as_slice(),
        )?;
    }
    Ok(metadata(config, digest))
}

pub(super) fn verify(path: &Path, config: &str) -> Result<()> {
    let header = inspect_header(path, true)?;
    let mut digest = Sha256::new();
    let mut stream = File::open(path)?;

    for (key, entry) in &header.tensors {
        stream.seek(SeekFrom::Start(
            header.header_len + 8 + entry.data_offsets[0],
        ))?;

        update(
            &mut digest,
            key,
            entry.dtype,
            &entry.shape,
            entry.payload_bytes(),
            &mut stream,
        )
        .map_err(|e| Error::Load(e.to_string()))?;
    }
    let mut expected = metadata(config, digest);
    expected.insert("format".into(), "pt".into());
    if expected != header.metadata {
        return Err(Error::Load(
            "invalid Nano adapter checkpoint, projection or factor commitment".into(),
        ));
    }
    Ok(())
}
