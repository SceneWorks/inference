use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core_family::ideogram_4_6::artifacts::{
    validate_component, verify_source_files, AffineComponent, AffineTier, AFFINE_GROUP_SIZE,
    BF16_SOURCE_REPO, BF16_SOURCE_REVISION, CONVERSION_SOURCE_FILES, LICENSE_FILE,
    MAGIC_PROMPT_SOURCE_FILES, MODIFIED_NOTICE, NOTICE_FILE, PACK_MANIFEST, SHARED_SOURCE_FILES,
};
use gen_core_family::ideogram_4_6::MODEL_ID;
use mlx_gen::gen_core::snapshot_inventory::{hex_lower, sha256_file_counted};
use mlx_gen::quant::quantize_cached;
use mlx_gen::safetensors_stream::{
    PlannedTensor, SafetensorsStreamReader, SafetensorsStreamWriter, StoredDtype,
    STREAM_COPY_CHUNK_BYTES,
};
use mlx_gen::{Error, Result};
use mlx_rs::{transforms::eval, Array};
use serde_json::{json, Value};

const MAX_SHARD_PAYLOAD: u64 = 5 * 1024 * 1024 * 1024;

/// Build one unpublished Ideogram 4.6 affine tier under a fresh destination.
///
/// Verify the exact official BF16 input, stream group-64 packed tensors into the two
/// tier component directories, and write the integrity manifest only after both pass
/// header validation. The pack references shared gated assets in the official
/// snapshot. Magic Prompt keeps its own canonical BF16 text encoder and adapter.
pub fn pack_dev_snapshot(source: &Path, destination: &Path, tier: AffineTier) -> Result<()> {
    if destination.try_exists()? {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 pack destination already exists: {}",
            destination.display()
        )));
    }
    let verified = verify_source_files(source, CONVERSION_SOURCE_FILES)?;
    let agreement = std::fs::read_to_string(&verified[LICENSE_FILE])?;
    let notice = agreement_notice(&agreement)?;
    std::fs::create_dir(destination)?;

    let mut modified = Vec::new();
    for component in AffineComponent::ALL {
        modified.extend(pack_component(&verified, destination, tier, component)?);
    }

    let license_target = destination.join(LICENSE_FILE);
    std::fs::create_dir_all(license_target.parent().expect("agreement has a parent"))?;
    std::fs::write(&license_target, agreement)?;
    let notice_target = destination.join(NOTICE_FILE);
    let mut notice = format!(
        "{notice}\n\nSceneWorks converted these Ideogram 4.6 Dev files to group-64 {}.\nOriginal snapshot is {BF16_SOURCE_REPO}@{BF16_SOURCE_REVISION}.\n\nFiles modified by SceneWorks\n\n",
        tier.label()
    );
    for file in &modified {
        notice.push_str(&relative_path(destination, file)?);
        notice.push('\n');
    }
    std::fs::write(&notice_target, notice)?;

    let mut files = BTreeMap::new();
    for path in modified.into_iter().chain([license_target, notice_target]) {
        let (hash, bytes) = sha256_file_counted(&path)?;
        files.insert(
            relative_path(destination, &path)?,
            json!({
                "size": bytes,
                "sha256": hex_lower(&hash),
            }),
        );
    }
    write_json(
        &destination.join(PACK_MANIFEST),
        &json!({
            "schema": 1,
            "model": MODEL_ID,
            "tier": tier.label(),
            "codec": "mlx_affine",
            "bits": tier.bits(),
            "group_size": AFFINE_GROUP_SIZE,
            "requires_license_acknowledgment": true,
            "agreement": LICENSE_FILE,
            "notice": NOTICE_FILE,
            "source": {
                "repo": BF16_SOURCE_REPO,
                "revision": BF16_SOURCE_REVISION,
                "gated": true,
                "converter_inputs": CONVERSION_SOURCE_FILES,
                "shared_runtime_files": SHARED_SOURCE_FILES,
                "magic_prompt_bf16_files": MAGIC_PROMPT_SOURCE_FILES,
            },
            "files": files,
        }),
    )
}

fn pack_component(
    source: &BTreeMap<&str, PathBuf>,
    destination: &Path,
    tier: AffineTier,
    component: AffineComponent,
) -> Result<Vec<PathBuf>> {
    let prefix = format!("{}/", component.id());
    let inputs: Vec<_> = source
        .iter()
        .filter(|(name, _)| name.starts_with(&prefix) && name.ends_with(".safetensors"))
        .map(|(_, path)| path.clone())
        .collect();
    let mut reader = SafetensorsStreamReader::open_files(&inputs)?;
    let plan = shard_plan(&reader, component, tier)?;
    let output = destination.join(tier.component_subdir(component));
    std::fs::create_dir_all(&output)?;

    let config_name = format!("{prefix}config.json");
    let config_path = output.join("config.json");
    let mut config: Value = serde_json::from_slice(&std::fs::read(&source[config_name.as_str()])?)
        .map_err(|error| Error::Msg(format!("Ideogram 4.6 {config_name}: {error}")))?;
    config["quantization"] = json!({ "bits": tier.bits(), "group_size": AFFINE_GROUP_SIZE });
    config["_modified_notice"] = json!(MODIFIED_NOTICE);
    write_json(&config_path, &config)?;

    let mut modified = vec![config_path];
    let count = plan.len();
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0_u64;
    let metadata = BTreeMap::from([("modified_notice".to_string(), MODIFIED_NOTICE.to_string())]);
    let mut scratch = vec![0; STREAM_COPY_CHUNK_BYTES];
    for (index, tensors) in plan.into_iter().enumerate() {
        let filename = format!(
            "{}-{:05}-of-{count:05}.safetensors",
            component.stem(),
            index + 1
        );
        let path = output.join(&filename);
        for tensor in &tensors {
            total_size += tensor.data_bytes()?;
            if weight_map
                .insert(tensor.name.clone(), filename.clone())
                .is_some()
            {
                return Err(Error::Msg(format!(
                    "duplicate Ideogram 4.6 packed tensor {}",
                    tensor.name
                )));
            }
        }
        let mut writer = SafetensorsStreamWriter::create(&path, tensors, Some(&metadata))?;
        write_shard(&mut reader, &mut writer, component, tier, &mut scratch)?;
        writer.finish()?;
        modified.push(path);
    }

    let index_path = output.join(component.index_name());
    write_json(
        &index_path,
        &json!({
            "metadata": { "total_size": total_size, "modified_notice": MODIFIED_NOTICE },
            "weight_map": weight_map,
        }),
    )?;
    modified.push(index_path);
    validate_component(tier, component, &output)?;
    Ok(modified)
}

fn shard_plan(
    reader: &SafetensorsStreamReader,
    component: AffineComponent,
    tier: AffineTier,
) -> Result<Vec<Vec<PlannedTensor>>> {
    let mut shards = Vec::new();
    let mut shard = Vec::new();
    let mut shard_bytes = 0;
    for (name, info) in reader.iter() {
        if info.dtype != StoredDtype::BF16 {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 {name}: expected a BF16 source tensor"
            )));
        }
        let tensors = if let Some(base) = name
            .strip_suffix(".weight")
            .filter(|base| component.should_pack(base))
        {
            let [rows, cols] = info.shape.as_slice() else {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 {name}: expected a matrix"
                )));
            };
            let (codes, side) = tier.packed_shapes(*rows, *cols)?;
            vec![
                PlannedTensor::new(name, StoredDtype::U32, codes.to_vec()),
                PlannedTensor::new(format!("{base}.scales"), StoredDtype::BF16, side.to_vec()),
                PlannedTensor::new(format!("{base}.biases"), StoredDtype::BF16, side.to_vec()),
            ]
        } else {
            vec![PlannedTensor::new(name, info.dtype, info.shape.clone())]
        };
        let bytes = tensors.iter().try_fold(0u64, |bytes, tensor| {
            Ok::<_, Error>(bytes + tensor.data_bytes()?)
        })?;
        if bytes > MAX_SHARD_PAYLOAD {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 {name}: affine tensor set exceeds shard limit"
            )));
        }
        if !shard.is_empty() && shard_bytes + bytes > MAX_SHARD_PAYLOAD {
            shards.push(std::mem::take(&mut shard));
            shard_bytes = 0;
        }
        shard.extend(tensors);
        shard_bytes += bytes;
    }
    if !shard.is_empty() {
        shards.push(shard);
    }
    Ok(shards)
}

fn write_shard(
    reader: &mut SafetensorsStreamReader,
    writer: &mut SafetensorsStreamWriter,
    component: AffineComponent,
    tier: AffineTier,
    scratch: &mut [u8],
) -> Result<()> {
    let mut pending = BTreeMap::<String, Array>::new();
    while let Some(name) = writer.next_name().map(str::to_owned) {
        let base = name.rsplit_once('.').and_then(|(base, suffix)| {
            (matches!(suffix, "weight" | "scales" | "biases") && component.should_pack(base))
                .then_some(base)
        });
        if let Some(base) = base {
            if !pending.contains_key(&name) {
                let source_key = format!("{base}.weight");
                let weight = reader.read_array(&source_key)?;
                weight.eval()?;
                let (codes, scales, biases) =
                    quantize_cached(&weight, AFFINE_GROUP_SIZE as i32, tier.bits() as i32)?;
                eval([&codes, &scales, &biases])?;
                pending.extend([
                    (source_key, codes),
                    (format!("{base}.scales"), scales),
                    (format!("{base}.biases"), biases),
                ]);
            }
            let tensor = pending.remove(&name).expect("planned affine tensor");
            writer.write_array(&name, &tensor)?;
        } else {
            let bytes = reader.require(&name)?.data_bytes;
            writer.write_from_reader_ranges(
                &name,
                reader,
                &[(name.as_str(), 0, bytes)],
                scratch,
            )?;
        }
    }
    if !pending.is_empty() {
        return Err(Error::Msg(
            "Ideogram 4.6 shard left unwritten affine companions".into(),
        ));
    }
    Ok(())
}

fn agreement_notice(agreement: &str) -> Result<&str> {
    agreement
        .split_once("text file that accompanies such copy: “")
        .and_then(|(_, rest)| rest.split_once("”;"))
        .map(|(notice, _)| notice)
        .filter(|notice| !notice.is_empty())
        .ok_or_else(|| {
            Error::Msg("pinned Ideogram 4.6 agreement is missing its attribution notice".into())
        })
}

fn relative_path(root: &Path, path: &Path) -> Result<String> {
    path.strip_prefix(root)
        .ok()
        .and_then(Path::to_str)
        .map(|path| path.replace('\\', "/"))
        .ok_or_else(|| Error::Msg(format!("invalid Ideogram 4.6 pack path {}", path.display())))
}

fn write_json(path: &Path, value: &Value) -> Result<()> {
    let bytes = serde_json::to_vec_pretty(value)
        .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))?;
    std::fs::write(path, bytes)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn notice_preserves_the_signed_attribution_clause() {
        let agreement = "retain the attribution in a text file that accompanies such copy: “Original attribution.”; carry modification notices";
        assert_eq!(
            agreement_notice(agreement).unwrap(),
            "Original attribution."
        );
        assert!(agreement_notice("no attribution clause").is_err());
    }
}
