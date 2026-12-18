use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{BufReader, Read, Write};
use std::path::{Path, PathBuf};

use gen_core::quant_affine::{pack_word, quantize_group};
use gen_core::runtime::ArtifactSeal;
use gen_core::safetensors_shards::ResolvedShardPath;
use gen_core::safetensors_stream::{PlannedTensor, SafetensorsSource, SafetensorsStreamWriter};
use gen_core::snapshot_inventory::{hex_lower, sha256_file_counted};
use gen_core::{Error, Result};
use serde_json::{json, Value};

use super::source::seal_source_files;
use super::{
    authorized_metadata, read_json, validate_component, validate_component_with_pins,
    AffineComponent, AffineTier, AFFINE_GROUP_SIZE, BF16_SOURCE_REPO, BF16_SOURCE_REVISION,
    CONVERSION_SOURCE_FILES, LICENSE_FILE, MAGIC_PROMPT_SOURCE_FILES, MODIFIED_NOTICE, NOTICE_FILE,
    PACK_MANIFEST, SHARED_SOURCE_FILES,
};
use crate::ideogram_4_6::MODEL_ID;

const MAX_SHARD_PAYLOAD: u64 = 5 * 1024 * 1024 * 1024;

/// Build one unpublished Ideogram 4.6 affine tier under a fresh destination.
///
/// Verify the exact official BF16 input, stream group-64 packed tensors into the two
/// tier component directories, and write the integrity manifest only after both pass
/// header validation. The pack references shared gated assets in the official
/// snapshot. Magic Prompt keeps its own canonical BF16 text encoder and adapter.
pub fn pack_dev_snapshot(source: &Path, destination: &Path, tier: AffineTier) -> Result<()> {
    ensure_fresh_destination(destination)?;
    let verified = seal_source_files(source, CONVERSION_SOURCE_FILES)?;
    pack_sealed_snapshot(&verified, destination, tier)
}

fn ensure_fresh_destination(destination: &Path) -> Result<()> {
    match fs::symlink_metadata(destination) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(error.into()),
        Ok(_) => Err(Error::Msg(format!(
            "Ideogram 4.6 pack destination already exists: {}",
            destination.display()
        ))),
    }
}

fn pack_sealed_snapshot(
    source: &BTreeMap<&str, ArtifactSeal>,
    destination: &Path,
    tier: AffineTier,
) -> Result<()> {
    let parent = destination
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let staging = tempfile::Builder::new()
        .prefix(".ideogram-affine-")
        .tempdir_in(parent)?;
    let root = staging.path();

    let agreement = fs::read_to_string(source[LICENSE_FILE].canonical_target_path())?;
    let mut modified = BTreeSet::new();
    for component in AffineComponent::ALL {
        for path in pack_component(source, root, tier, component)? {
            modified.insert(relative_path(root, &path)?);
        }
    }

    let license_target = root.join(LICENSE_FILE);
    fs::create_dir_all(license_target.parent().expect("agreement has a parent"))?;
    write_file(&license_target, agreement.as_bytes())?;
    write_file(
        &root.join(NOTICE_FILE),
        render_notice(&agreement, tier, modified.iter().map(String::as_str))?.as_bytes(),
    )?;
    let files = modified
        .iter()
        .map(String::as_str)
        .chain([LICENSE_FILE, NOTICE_FILE])
        .map(|name| Ok((name, pack_file_record(&root.join(name))?)))
        .collect::<Result<BTreeMap<_, _>>>()?;
    let mut manifest = pack_identity(tier);
    manifest["files"] = json!(files);
    write_json(&root.join(PACK_MANIFEST), manifest)?;

    for seal in source.values() {
        seal.verify_unchanged()?;
    }
    ensure_fresh_destination(destination)?;
    fs::rename(root, destination)?;
    Ok(())
}

fn pack_identity(tier: AffineTier) -> Value {
    json!({
        "schema": 1,
        "model": MODEL_ID,
        "tier": tier.label(),
        "codec": "mlx_affine",
        "conversion": tier.conversion_id(),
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
    })
}

fn render_notice<'a>(
    agreement: &str,
    tier: AffineTier,
    modified: impl Iterator<Item = &'a str>,
) -> Result<String> {
    let attribution = agreement_notice(agreement)?;
    let mut notice = format!(
        "{attribution}\n\nSceneWorks converted these Ideogram 4.6 Dev files to group-64 {}.\nOriginal snapshot is {BF16_SOURCE_REPO}@{BF16_SOURCE_REVISION}.\n\nFiles modified by SceneWorks\n\n",
        tier.label()
    );
    for file in modified {
        notice.push_str(file);
        notice.push('\n');
    }
    Ok(notice)
}

fn pack_file_record(path: &Path) -> Result<Value> {
    let (hash, size) = sha256_file_counted(path)?;
    Ok(json!({ "size": size, "sha256": hex_lower(&hash) }))
}

/// Verify the selected pack identity, complete file set, and every constituent file digest.
/// Installers should also pin the manifest bytes against their distribution or derivation record.
pub fn verify_dev_pack(root: &Path, tier: AffineTier) -> Result<()> {
    let license = CONVERSION_SOURCE_FILES
        .iter()
        .find(|file| file.path == LICENSE_FILE)
        .expect("conversion source includes the agreement");
    verify_pack(
        root,
        tier,
        &json!({ "size": license.size, "sha256": license.sha256 }),
    )
}

/// A runtime pack ties the two selected components and their agreement sidecars to one
/// admitted manifest. It permits authenticated Hub members linked to the same repo's blobs.
pub struct RuntimeAffinePack {
    pub root: PathBuf,
    pub pins: BTreeMap<PathBuf, ArtifactSeal>,
    pub transformer_shards: Vec<ResolvedShardPath>,
    pub text_encoder_shards: Vec<ResolvedShardPath>,
}

pub fn bind_runtime_pack(
    spec: &gen_core::LoadSpec,
    dit: &Path,
    text: &Path,
    tier: AffineTier,
) -> Result<RuntimeAffinePack> {
    let dit = std::path::absolute(dit)?;
    let text = std::path::absolute(text)?;
    let dit_suffix = tier.component_subdir(AffineComponent::Transformer);
    let text_suffix = tier.component_subdir(AffineComponent::TextEncoder);
    let invalid =
        || Error::Msg("Ideogram 4.6 affine components must use one canonical pack tier".into());
    let root = dit.parent().and_then(Path::parent).ok_or_else(invalid)?;
    if dit != root.join(&dit_suffix) || text != root.join(&text_suffix) {
        return Err(invalid());
    }
    if let Some(source) = spec.components.get(super::AFFINE_PACK_COMPONENT) {
        let gen_core::WeightsSource::Dir(path) = source else {
            return Err(invalid());
        };
        if std::path::absolute(path)? != root {
            return Err(invalid());
        }
    }
    let canonical = fs::canonicalize(root)?;
    if fs::canonicalize(&dit)? != canonical.join(&dit_suffix)
        || fs::canonicalize(&text)? != canonical.join(&text_suffix)
    {
        return Err(invalid());
    }
    let manifest_path = root.join(PACK_MANIFEST);
    let roots = gen_core::safetensors_shards::snapshot_shard_roots(root)?;
    authorized_metadata(&manifest_path, &roots)?;
    authorized_metadata(&root.join(NOTICE_FILE), &roots)?;
    let manifest_pin = super::bind_file(spec, root, &manifest_path)?;
    let mut manifest = manifest_pin.read_unchanged(|path| {
        if fs::metadata(path)?.len() > 2 * 1024 * 1024 {
            return Err(Error::Msg(
                "Ideogram 4.6 affine manifest exceeds 2 MiB".into(),
            ));
        }
        read_json(path)
    })?;
    let records = manifest
        .as_object_mut()
        .and_then(|value| value.remove("files"))
        .ok_or_else(|| Error::Msg("Ideogram 4.6 affine pack has no file inventory".into()))?;
    if manifest != pack_identity(tier) {
        return Err(Error::Msg(
            "Ideogram 4.6 affine pack identity differs from the requested tier".into(),
        ));
    }
    let inventory = records
        .as_object()
        .ok_or_else(|| Error::Msg("Invalid Ideogram 4.6 affine file inventory".into()))?;
    let mut pins = BTreeMap::<PathBuf, ArtifactSeal>::new();
    let mut selected = BTreeSet::<String>::new();
    let mut bind_member = |path: &Path| -> Result<ArtifactSeal> {
        if let Some(pin) = pins.get(path) {
            return Ok(pin.clone());
        }
        let name = relative_path(root, path)?;
        let entry = inventory.get(&name).ok_or_else(|| {
            Error::Msg(format!(
                "Ideogram 4.6 affine manifest does not admit {name}"
            ))
        })?;
        let (Some(size), Some(digest)) = (entry["size"].as_u64(), entry["sha256"].as_str()) else {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 affine manifest lacks a file identity for {name}"
            )));
        };
        let pin = if name == LICENSE_FILE {
            super::bind_bf16_file(spec, root, LICENSE_FILE)?
        } else {
            super::bind_file(spec, root, path)?
        };
        super::verify_file_identity(&pin, size, digest)?;
        pins.insert(path.to_owned(), pin.clone());
        selected.insert(name);
        Ok(pin)
    };
    let agreement = bind_member(&root.join(LICENSE_FILE))?;
    let notice = bind_member(&root.join(NOTICE_FILE))?;
    let transformer_shards = validate_component_with_pins(
        tier,
        AffineComponent::Transformer,
        &dit,
        Some(&mut bind_member),
    )?;
    let text_encoder_shards = validate_component_with_pins(
        tier,
        AffineComponent::TextEncoder,
        &text,
        Some(&mut bind_member),
    )?;
    if inventory.len() != selected.len() {
        return Err(Error::Msg(
            "Ideogram 4.6 affine manifest differs from the selected file closure".into(),
        ));
    }
    let agreement_text =
        agreement.read_unchanged(|path| Ok::<_, Error>(fs::read_to_string(path)?))?;
    let expected_notice = render_notice(
        &agreement_text,
        tier,
        selected
            .iter()
            .map(String::as_str)
            .filter(|name| !matches!(*name, NOTICE_FILE | LICENSE_FILE)),
    )?;
    if notice.read_unchanged(|path| Ok::<_, Error>(fs::read_to_string(path)?))? != expected_notice {
        return Err(Error::Msg(
            "Ideogram 4.6 affine pack attribution or modification notice differs".into(),
        ));
    }
    pins.insert(manifest_path, manifest_pin);
    Ok(RuntimeAffinePack {
        root: root.to_owned(),
        pins,
        transformer_shards,
        text_encoder_shards,
    })
}

fn verify_pack(root: &Path, tier: AffineTier, agreement: &Value) -> Result<()> {
    let invalid = |detail: &str| Error::Msg(format!("Ideogram 4.6 affine pack {detail}"));
    let root = fs::canonicalize(root)?;
    let mut files = BTreeSet::new();
    let license_dir = Path::new(LICENSE_FILE)
        .parent()
        .expect("agreement has a parent");
    let dirs = [
        PathBuf::from(tier.label()),
        tier.component_subdir(AffineComponent::Transformer),
        tier.component_subdir(AffineComponent::TextEncoder),
        license_dir.to_path_buf(),
    ];
    inventory_pack(&root, &root, &dirs, &mut files)?;
    files.remove(PACK_MANIFEST);
    let path = authorized_metadata(&root.join(PACK_MANIFEST), std::slice::from_ref(&root))?;
    let mut manifest = read_json(&path)?;
    let records = manifest
        .as_object_mut()
        .and_then(|object| object.remove("files"))
        .ok_or_else(|| invalid("has no manifest file inventory"))?;
    if manifest != pack_identity(tier) || records[LICENSE_FILE] != *agreement {
        return Err(invalid(
            "does not have the requested identity and agreement",
        ));
    }

    let mut expected = BTreeSet::from([LICENSE_FILE.to_owned(), NOTICE_FILE.to_owned()]);
    for component in AffineComponent::ALL {
        let dir = root.join(tier.component_subdir(component));
        if !dir.is_dir() {
            return Err(invalid("is missing a component directory"));
        }
        for path in [dir.join("config.json"), dir.join(component.index_name())] {
            expected.insert(relative_path(&root, &path)?);
        }
        for shard in validate_component(tier, component, &dir)? {
            expected.insert(relative_path(&root, &shard.loader_path)?);
        }
    }
    if expected != files
        || records.as_object().is_none_or(|records| {
            records.len() != expected.len() || records.keys().any(|key| !expected.contains(key))
        })
    {
        return Err(invalid(
            "file inventory differs from the requested component closure",
        ));
    }
    for name in &expected {
        if pack_file_record(&root.join(name))? != records[name] {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 affine pack integrity failed for {name}"
            )));
        }
    }
    let agreement = fs::read_to_string(root.join(LICENSE_FILE))?;
    let notice = render_notice(
        &agreement,
        tier,
        expected
            .iter()
            .map(String::as_str)
            .filter(|name| !matches!(*name, LICENSE_FILE | NOTICE_FILE)),
    )?;
    if fs::read_to_string(root.join(NOTICE_FILE))? != notice {
        return Err(invalid("attribution or modification notice differs"));
    }
    Ok(())
}

fn inventory_pack(
    root: &Path,
    dir: &Path,
    directories: &[PathBuf],
    files: &mut BTreeSet<String>,
) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let name = relative_path(root, &path)?;
        let kind = entry.file_type()?;
        if kind.is_file() {
            files.insert(name);
        } else if kind.is_dir() && directories.iter().any(|dir| root.join(dir) == path) {
            inventory_pack(root, &path, directories, files)?;
        } else {
            return Err(Error::Msg(format!(
                "unexpected Ideogram 4.6 affine pack entry {name}"
            )));
        }
    }
    Ok(())
}

fn pack_component(
    source: &BTreeMap<&str, ArtifactSeal>,
    destination: &Path,
    tier: AffineTier,
    component: AffineComponent,
) -> Result<Vec<PathBuf>> {
    let prefix = format!("{}/", component.id());
    let inputs = source
        .iter()
        .filter(|(name, _)| name.starts_with(&prefix) && name.ends_with(".safetensors"))
        .map(|(_, seal)| SafetensorsSource::open(seal.canonical_target_path()))
        .collect::<Result<Vec<_>>>()?;
    let mut tensors = BTreeMap::new();
    for input in &inputs {
        for name in input.tensors().keys() {
            if tensors.insert(name.as_str(), input).is_some() {
                return Err(Error::Msg(format!(
                    "duplicate source Ideogram 4.6 tensor {name}"
                )));
            }
        }
    }
    let plan = shard_plan(&tensors, component, tier)?;
    let output = destination.join(tier.component_subdir(component));
    std::fs::create_dir_all(&output)?;

    let config_name = format!("{prefix}config.json");
    let config_path = output.join("config.json");
    let mut config: Value = serde_json::from_slice(&fs::read(
        source[config_name.as_str()].canonical_target_path(),
    )?)
    .map_err(|error| Error::Msg(format!("Ideogram 4.6 {config_name}: {error}")))?;
    config["quantization"] = json!({ "bits": tier.bits(), "group_size": AFFINE_GROUP_SIZE });
    config["_modified_notice"] = json!(MODIFIED_NOTICE);
    write_json(&config_path, config)?;

    let mut modified = vec![config_path];
    let count = plan.len();
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0_u64;
    let metadata = BTreeMap::from([("modified_notice".to_string(), MODIFIED_NOTICE.to_string())]);
    for (index, shard) in plan.into_iter().enumerate() {
        let filename = format!(
            "{}-{:05}-of-{count:05}.safetensors",
            component.stem(),
            index + 1
        );
        let path = output.join(&filename);
        for tensor in &shard {
            total_size += tensor.bytes()?;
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
        let mut writer = SafetensorsStreamWriter::create_canonical(&path, shard, &metadata)?;
        write_shard(&tensors, &mut writer, component, tier)?;
        writer.finish()?;
        modified.push(path);
    }

    let index_path = output.join(component.index_name());
    write_json(
        &index_path,
        json!({
            "metadata": { "total_size": total_size, "modified_notice": MODIFIED_NOTICE },
            "weight_map": weight_map,
        }),
    )?;
    modified.push(index_path);
    validate_component(tier, component, &output)?;
    Ok(modified)
}

fn shard_plan(
    sources: &BTreeMap<&str, &SafetensorsSource>,
    component: AffineComponent,
    tier: AffineTier,
) -> Result<Vec<Vec<PlannedTensor>>> {
    let mut shards = Vec::new();
    let mut shard = Vec::new();
    let mut shard_bytes = 0;
    for (&name, source) in sources {
        let info = source.get(name)?;
        if info.dtype != "BF16" {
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
                output_tensor(name.into(), "U32", codes.to_vec()),
                output_tensor(format!("{base}.scales"), "BF16", side.to_vec()),
                output_tensor(format!("{base}.biases"), "BF16", side.to_vec()),
            ]
        } else {
            vec![output_tensor(name.into(), "BF16", info.shape.clone())]
        };
        let bytes = tensors.iter().try_fold(0u64, |bytes, tensor| {
            Ok::<_, Error>(bytes + tensor.bytes()?)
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

fn output_tensor(name: String, dtype: &str, shape: Vec<usize>) -> PlannedTensor {
    PlannedTensor {
        name,
        dtype: dtype.into(),
        shape,
    }
}

fn write_shard(
    sources: &BTreeMap<&str, &SafetensorsSource>,
    writer: &mut SafetensorsStreamWriter,
    component: AffineComponent,
    tier: AffineTier,
) -> Result<()> {
    let mut pending = BTreeMap::<String, Vec<u8>>::new();
    while let Some(name) = writer.next_name().map(str::to_owned) {
        let base = name.rsplit_once('.').and_then(|(base, suffix)| {
            (matches!(suffix, "weight" | "scales" | "biases") && component.should_pack(base))
                .then_some(base)
        });
        if let Some(base) = base {
            if !pending.contains_key(&name) {
                if !pending.is_empty() {
                    return Err(Error::Msg(
                        "overlapping Ideogram 4.6 affine tensor plans".into(),
                    ));
                }
                let key = format!("{base}.weight");
                let source = sources[key.as_str()];
                let groups = source.get(&key)?.bytes() / (2 * AFFINE_GROUP_SIZE as u64);
                let [codes, scales, biases] =
                    pack_matrix(BufReader::new(source.reader(&key)?), groups as usize, tier)
                        .map_err(|error| Error::Msg(format!("Ideogram 4.6 {key}: {error}")))?;
                pending.extend([
                    (key, codes),
                    (format!("{base}.scales"), scales),
                    (format!("{base}.biases"), biases),
                ]);
            }
            let bytes = pending.remove(&name).expect("planned affine tensor");
            writer.write(&name, &bytes)?;
        } else {
            let source = sources[name.as_str()];
            writer.write_from(&name, source.reader(&name)?, source.get(&name)?.bytes())?;
        }
    }
    if !pending.is_empty() {
        return Err(Error::Msg(
            "Ideogram 4.6 shard left unwritten affine companions".into(),
        ));
    }
    Ok(())
}

fn pack_matrix(mut source: impl Read, groups: usize, tier: AffineTier) -> Result<[Vec<u8>; 3]> {
    let bits = tier.bits();
    let levels = ((1 << bits) - 1) as f32;
    let mut packed = Vec::with_capacity(groups * (AFFINE_GROUP_SIZE * bits / 8));
    let mut scales = Vec::with_capacity(groups * 2);
    let mut biases = Vec::with_capacity(groups * 2);
    let mut bytes = [0; 2 * AFFINE_GROUP_SIZE];
    let mut weights = [0.0; AFFINE_GROUP_SIZE];
    let mut codes = [0; AFFINE_GROUP_SIZE];
    for _ in 0..groups {
        source.read_exact(&mut bytes)?;
        for (weight, bytes) in weights.iter_mut().zip(bytes.chunks_exact(2)) {
            let bits = u16::from_le_bytes([bytes[0], bytes[1]]);
            // Keep a canonical positive zero during packing. Dense tensors retain every bit.
            *weight = if bits == 0x8000 {
                0.0
            } else {
                f32::from_bits(u32::from(bits) << 16)
            };
            if !weight.is_finite() {
                return Err(Error::Msg("nonfinite BF16 source weight".into()));
            }
        }
        let (scale, bias) = quantize_group(&weights, levels, &mut codes);
        if !scale.is_finite() {
            return Err(Error::Msg("affine scale overflow".into()));
        }
        for word in codes.chunks_exact(32 / bits) {
            packed.extend_from_slice(&pack_word(word, bits).to_le_bytes());
        }
        scales.extend_from_slice(&bf16_bytes(scale));
        biases.extend_from_slice(&bf16_bytes(bias));
    }
    Ok([packed, scales, biases])
}

fn bf16_bytes(value: f32) -> [u8; 2] {
    // Round to nearest, ties to even, exactly as the BF16 cast of the F32 affine statistics.
    let bits = value.to_bits();
    (((bits + 0x7fff + ((bits >> 16) & 1)) >> 16) as u16).to_le_bytes()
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

fn write_json(path: &Path, mut value: Value) -> Result<()> {
    value.sort_all_objects();
    let bytes = serde_json::to_vec_pretty(&value)
        .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))?;
    write_file(path, &bytes)
}

fn write_file(path: &Path, bytes: &[u8]) -> Result<()> {
    let mut file = File::create_new(path)?;
    file.write_all(bytes)?;
    file.sync_all()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bytes(values: impl IntoIterator<Item = f32>) -> Vec<u8> {
        values.into_iter().flat_map(bf16_bytes).collect()
    }

    #[test]
    fn portable_affine_bytes_preserve_word_order_and_bf16_rounding() {
        for tier in [AffineTier::Q4, AffineTier::Q8] {
            let levels = ((1 << tier.bits()) - 1) as f32;
            let mut values = [0.0; 3 * AFFINE_GROUP_SIZE];
            for (index, value) in values[..AFFINE_GROUP_SIZE - 1].iter_mut().enumerate() {
                *value = -4.0 + (index % 16) as f32 * 0.5;
            }
            values[AFFINE_GROUP_SIZE - 1] = -4.0 + levels * 0.5;
            values[AFFINE_GROUP_SIZE..2 * AFFINE_GROUP_SIZE].fill(-1.5);
            values[2 * AFFINE_GROUP_SIZE..].fill(-0.0);
            let raw = bytes(values);
            let [words, scales, biases] = pack_matrix(raw.as_slice(), 3, tier).unwrap();
            assert_eq!(
                &words[..4],
                match tier {
                    AffineTier::Q4 => [0x10, 0x32, 0x54, 0x76],
                    AffineTier::Q8 => [0x00, 0x01, 0x02, 0x03],
                }
            );
            let stride = AFFINE_GROUP_SIZE * tier.bits() / 8;
            assert_eq!(
                words[stride - 1],
                if tier == AffineTier::Q4 { 0xfe } else { 0xff }
            );
            assert!(words[stride..].iter().all(|&code| code == 0));
            assert_eq!(scales, [0x00, 0x3f, 0, 0, 0, 0]);
            assert_eq!(biases, [0x80, 0xc0, 0xc0, 0xbf, 0x00, 0x00]);
        }
        assert_eq!(bf16_bytes(f32::from_bits(0x3f80_8000)), [0x80, 0x3f]);
        assert_eq!(bf16_bytes(f32::from_bits(0x3f81_8000)), [0x82, 0x3f]);
        assert!(pack_matrix(bytes([f32::INFINITY; 64]).as_slice(), 1, AffineTier::Q4).is_err());
        assert!(pack_matrix(&[0; 127][..], 1, AffineTier::Q4).is_err());
    }

    fn fixture_component(root: &Path, component: AffineComponent) {
        let dir = root.join(component.id());
        fs::create_dir(&dir).unwrap();
        fs::write(
            dir.join("config.json"),
            b"{\"z\": 3, \"a\": {\"z\": false, \"a\": 3.25}}",
        )
        .unwrap();

        let (prefix, blocks, leaves, extras): (&str, usize, &[&str], &[&str]) = match component {
            AffineComponent::Transformer => (
                "layers",
                34,
                &[
                    "attention.to_q",
                    "attention.to_k",
                    "attention.to_v",
                    "attention.to_out.0",
                    "feed_forward.w1",
                    "feed_forward.w2",
                    "feed_forward.w3",
                    "adaln_modulation",
                ],
                &[
                    "input_proj",
                    "llm_cond_proj",
                    "t_embedding.mlp_in",
                    "t_embedding.mlp_out",
                    "adaln_proj",
                    "ref_latent_proj",
                    "final_layer.adaln_modulation",
                    "final_layer.linear",
                ],
            ),
            AffineComponent::TextEncoder => (
                "language_model.layers",
                36,
                &[
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.gate_proj",
                    "mlp.up_proj",
                    "mlp.down_proj",
                ],
                &[],
            ),
        };
        let mut layout = Vec::new();
        for block in 0..blocks {
            for leaf in leaves {
                let name = format!("{prefix}.{block}.{leaf}.weight");
                layout.push(output_tensor(name, "BF16", vec![1, AFFINE_GROUP_SIZE]));
            }
        }
        for name in extras {
            layout.push(output_tensor(
                format!("{name}.weight"),
                "BF16",
                vec![1, AFFINE_GROUP_SIZE],
            ));
        }
        let islands = component.required_dense_weights();
        for island in islands {
            layout.push(output_tensor((*island).to_string(), "BF16", vec![1]));
        }
        for index in islands.len()..component.dense_tensor_count() {
            layout.push(output_tensor(format!("dense-{index}"), "BF16", vec![1]));
        }
        let path = dir.join(format!("{}.safetensors", component.stem()));
        let mut writer = SafetensorsStreamWriter::create(&path, layout, &BTreeMap::new()).unwrap();
        let packed = bytes((0..AFFINE_GROUP_SIZE).map(|index| index as f32 - 7.0));
        while let Some(name) = writer.next_name().map(str::to_owned) {
            let matrix = name
                .strip_suffix(".weight")
                .is_some_and(|base| component.should_pack(base));
            writer
                .write(&name, if matrix { &packed } else { &[0, 0x80] })
                .unwrap();
        }
        writer.finish().unwrap();
    }

    #[test]
    fn clean_installs_are_identical_and_reject_tampering_or_wrong_tier() {
        let scratch = tempfile::tempdir().unwrap();
        let root = scratch.path();
        for component in AffineComponent::ALL {
            fixture_component(root, component);
        }
        let fixture_license = root.join(LICENSE_FILE);
        fs::create_dir(fixture_license.parent().unwrap()).unwrap();
        fs::write(
            &fixture_license,
            "text file that accompanies such copy: “Synthetic attribution.”;",
        )
        .unwrap();

        let fixture_files = [
            LICENSE_FILE,
            "text_encoder/config.json",
            "transformer/config.json",
            "transformer/diffusion_pytorch_model.safetensors",
            "text_encoder/model.safetensors",
        ];
        let files = fixture_files
            .into_iter()
            .map(|name| (name, ArtifactSeal::pin(root.join(name)).unwrap()))
            .collect::<BTreeMap<_, _>>();
        let agreement = pack_file_record(&fixture_license).unwrap();
        let installs = root.join("install");
        for (tier, wrong_tier) in [
            (AffineTier::Q4, AffineTier::Q8),
            (AffineTier::Q8, AffineTier::Q4),
        ] {
            let first = installs.join(tier.label());
            let second = installs.join(format!("second-{}", tier.label()));
            pack_sealed_snapshot(&files, &first, tier).unwrap();
            pack_sealed_snapshot(&files, &second, tier).unwrap();
            let manifest = fs::read(first.join(PACK_MANIFEST)).unwrap();
            assert_eq!(manifest, fs::read(second.join(PACK_MANIFEST)).unwrap());
            verify_pack(&first, tier, &agreement).unwrap();
            verify_pack(&second, tier, &agreement).unwrap();
            assert!(verify_pack(&first, wrong_tier, &agreement).is_err());
            assert!(verify_dev_pack(&first, tier)
                .unwrap_err()
                .to_string()
                .contains("agreement"));

            let spec = gen_core::LoadSpec::new(gen_core::WeightsSource::Dir(first.clone()));
            let dit_dir = tier.component_subdir(AffineComponent::Transformer);
            let text_dir = tier.component_subdir(AffineComponent::TextEncoder);
            let dit = first.join(&dit_dir);
            let text = first.join(&text_dir);
            let runtime_error = |result: Result<RuntimeAffinePack>| {
                result
                    .err()
                    .expect("runtime binding must reject the pack")
                    .to_string()
            };
            assert!(
                runtime_error(bind_runtime_pack(&spec, &dit, &text, wrong_tier))
                    .contains("canonical pack tier")
            );
            assert!(
                runtime_error(bind_runtime_pack(&spec, &dit, &second.join(text_dir), tier))
                    .contains("canonical pack tier")
            );
            // The refusal names the bound file by its native path.
            assert!(runtime_error(bind_runtime_pack(&spec, &dit, &text, tier))
                .contains(&LICENSE_FILE.replace('/', std::path::MAIN_SEPARATOR_STR)));

            let mut reject_shard = |path: &Path| {
                if path.extension().is_some_and(|ext| ext == "safetensors") {
                    return Err(Error::Msg("unadmitted shard".into()));
                }
                super::super::bind_file(&spec, &first, path)
            };
            assert!(validate_component_with_pins(
                tier,
                AffineComponent::TextEncoder,
                &text,
                Some(&mut reject_shard),
            )
            .unwrap_err()
            .to_string()
            .contains("unadmitted shard"));

            let relative = tier
                .component_subdir(AffineComponent::TextEncoder)
                .join("model-00001-of-00001.safetensors");
            let source = SafetensorsSource::open(&first.join(&relative)).unwrap();
            assert_eq!(
                source.read("language_model.embed_tokens.weight").unwrap(),
                [0, 0x80]
            );
            let mut shard_bytes = fs::read(first.join(&relative)).unwrap();
            let header_size = u64::from_le_bytes(shard_bytes[..8].try_into().unwrap()) as usize;
            let header: Value = serde_json::from_slice(&shard_bytes[8..8 + header_size]).unwrap();
            assert_eq!(header["__metadata__"]["modified_notice"], MODIFIED_NOTICE);
            fs::create_dir(first.join(wrong_tier.label())).unwrap();
            assert!(verify_pack(&first, tier, &agreement).is_err());
            fs::remove_dir(first.join(wrong_tier.label())).unwrap();
            *shard_bytes.last_mut().unwrap() ^= 1;
            fs::write(first.join(&relative), shard_bytes).unwrap();
            assert!(verify_pack(&first, tier, &agreement)
                .unwrap_err()
                .to_string()
                .contains("integrity failed"));
            assert!(pack_sealed_snapshot(&files, &second, tier).is_err());
            assert_eq!(manifest, fs::read(second.join(PACK_MANIFEST)).unwrap());
        }

        let invalid = installs.join("failed");
        fs::write(root.join("text_encoder/config.json"), b"null").unwrap();
        assert!(pack_sealed_snapshot(&files, &invalid, AffineTier::Q4).is_err());
        assert!(!invalid.exists());
        assert!(fs::read_dir(&installs).unwrap().all(|entry| {
            !entry
                .unwrap()
                .file_name()
                .to_string_lossy()
                .starts_with(".ideogram-affine-")
        }));
    }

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
