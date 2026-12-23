//! Shared CPU packer for the two Glimmer Q8 preparation examples. This is
//! deliberately separate from the generic prepare API, which cannot seal a
//! Glimmer release. Only the pinned full BF16 base can enter through run().

use core_llm::{
    adapter::glimmer::{verify_base, Variant},
    check_prepare_output,
    glimmer::Config,
    inspect_safetensors_header, LoadSpec, SafetensorsHeader,
};
use half::bf16;
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs::{self, File},
    io::{Read, Seek, SeekFrom, Write},
    path::Path,
};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const INDEX: &str = "model.safetensors.index.json";
// Candidate layout only. Serving accepts a release after independent readback.
pub const MLX_GROUP: usize = 32;
const MLX_V3: &str = "mlx-q8-v3";

fn retain_residual_writers(recipe: Option<&str>) -> Result<bool> {
    match recipe {
        None => Ok(false),
        Some(MLX_V3) if crate::MLX => Ok(true),
        _ => Err("unsupported Glimmer Q8 recipe".into()),
    }
}

fn affine_plane_bytes(values: u64) -> u64 {
    values / MLX_GROUP as u64 * 2
}

const CHUNK_VALUES: usize = if cfg!(test) {
    32 * 1024
} else {
    4 * 1024 * 1024
};

// Applied only after validating every key against the frozen dense schema.
// Norms, biases, patch/position tables, vision adapter and projector stay BF16.
// Candle v4 packs only the two MLP expansions fed by the same normalized rows.
fn packed(name: &str, shape: &[usize], retain_residual_writers: bool) -> bool {
    if shape.len() != 2 {
        return false;
    }
    if name.starts_with("model.language_model.layers.") {
        if crate::MLX
            && retain_residual_writers
            && (name.ends_with(".self_attn.o_proj.weight")
                || name.ends_with(".mlp.down_proj.weight"))
        {
            return false;
        }
        return crate::MLX
            || name.ends_with(".mlp.gate_proj.weight")
            || name.ends_with(".mlp.up_proj.weight");
    }
    crate::MLX
        && (matches!(
            name,
            "lm_head.weight" | "model.language_model.embed_tokens.weight"
        ) || name.starts_with("model.vision_tower.layers."))
}

// Output parts are stored consecutively, in the order returned by pack().
// Precompute their extents to stream even the 2.69 GB vocabulary matrices.
fn layout(src: &SafetensorsHeader, retain_residual_writers: bool) -> Result<(Value, u64)> {
    let mut table = json!({});
    let mut offset = 0;
    for (name, tensor) in &src.tensors {
        let mut add = |key: &str, dtype: &str, shape: &[usize], size: u64| {
            let end = offset + size;
            table[key] = json!({"dtype": dtype, "shape": shape, "data_offsets": [offset, end]});
            offset = end;
        };
        if !packed(name, &tensor.shape, retain_residual_writers) {
            add(name, "BF16", &tensor.shape, tensor.payload_bytes());
            continue;
        }
        let (rows, cols) = (tensor.shape[0], tensor.shape[1]);
        if !cols.is_multiple_of(64) || cols > CHUNK_VALUES || cols == 0 {
            return Err(format!("unsupported Glimmer Q8 row: {name}").into());
        }
        let count = (rows * cols) as u64;
        if crate::MLX {
            let stem = name
                .strip_suffix(".weight")
                .ok_or("expected matrix weight")?;
            add(name, "U32", &[rows, cols / 4], count);
            for suffix in ["scales", "biases"] {
                add(
                    &format!("{stem}.{suffix}"),
                    "BF16",
                    &[rows, cols / MLX_GROUP],
                    affine_plane_bytes(count),
                );
            }
        } else {
            add(name, "U8", &[rows, cols / 32, 34], count / 32 * 34);
        }
    }
    Ok((table, offset))
}

fn convert(
    input: &Path,
    header: &SafetensorsHeader,
    output: &Path,
    retain_residual_writers: bool,
) -> Result<(Value, u64)> {
    let (table, total) = layout(header, retain_residual_writers)?;
    let mut encoded = serde_json::to_vec(&table)?;
    encoded.resize(encoded.len().next_multiple_of(8), b' ');
    let mut source = File::open(input)?;
    let mut dest = File::create_new(output)?;
    dest.write_all(&(encoded.len() as u64).to_le_bytes())?;
    dest.write_all(&encoded)?;
    let start = dest.stream_position()?;
    for (name, tensor) in &header.tensors {
        let base = start + table[name]["data_offsets"][0].as_u64().unwrap();
        source.seek(SeekFrom::Start(
            8 + header.header_len + tensor.data_offsets[0],
        ))?;
        let bytes = tensor.payload_bytes();
        if !packed(name, &tensor.shape, retain_residual_writers) {
            dest.seek(SeekFrom::Start(base))?;
            if std::io::copy(&mut (&mut source).take(bytes), &mut dest)? != bytes {
                return Err(format!("short BF16 read for {name}").into());
            }
            continue;
        }
        let cols = tensor.shape[1];
        let count = bytes / 2;
        let mut written = 0;
        let mut chunk = vec![0; 2 * (CHUNK_VALUES / cols * cols).min(count as usize)];
        while written < count {
            chunk.truncate(((count - written) * 2) as usize);
            source.read_exact(&mut chunk)?;
            let values: Vec<_> = chunk
                .chunks_exact(2)
                .map(|x| bf16::from_le_bytes([x[0], x[1]]))
                .collect();
            let parts = crate::pack(&values, cols)?;
            let n = values.len() as u64;
            let offsets = if crate::MLX {
                let position = count + affine_plane_bytes(written);
                let size = affine_plane_bytes(n);
                vec![
                    (written, n),
                    (position, size),
                    (position + affine_plane_bytes(count), size),
                ]
            } else {
                vec![(written / 32 * 34, n / 32 * 34)]
            };
            if parts.len() != offsets.len() {
                return Err(format!("missing packed component: {name}").into());
            }
            for (part, (offset, size)) in parts.iter().zip(offsets) {
                if part.len() as u64 != size {
                    return Err(format!("wrong packed size: {name}").into());
                }
                dest.seek(SeekFrom::Start(base + offset))?;
                dest.write_all(part)?;
            }
            written += n;
        }
    }
    dest.sync_all()?;
    if dest.metadata()?.len() != start + total {
        return Err("incomplete Glimmer Q8 shard".into());
    }
    Ok((table, total))
}

pub fn run() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let [source, out] = args.as_slice() else {
        return Err("expected <publisher snapshot> <new staging directory>".into());
    };
    let recipe = std::env::var("GLIMMER_Q8_RECIPE");
    let retain_residual_writers = match &recipe {
        Ok(recipe) => retain_residual_writers(Some(recipe))?,
        Err(std::env::VarError::NotPresent) => retain_residual_writers(None)?,
        Err(error) => return Err(error.to_string().into()),
    };
    let root = Path::new(source);
    let out = Path::new(out);
    check_prepare_output(root, out)?;
    let base = verify_base(&LoadSpec::dense(source), Variant::Bf16)?;
    let config = Config::parse(&serde_json::from_slice(&fs::read(
        root.join("config.json"),
    )?)?)?;
    let index: Value = serde_json::from_slice(&fs::read(root.join(INDEX))?)?;
    let mut original: BTreeMap<String, String> =
        serde_json::from_value(index["weight_map"].clone())?;
    let mut shards = Vec::new();
    for path in base.shards() {
        let file = path
            .file_name()
            .and_then(|s| s.to_str())
            .ok_or("invalid shard")?;
        let header = inspect_safetensors_header(path)?;
        let mut length = 8 + header.header_len;
        for (name, tensor) in &header.tensors {
            if original.remove(name).as_deref() != Some(file) {
                return Err(format!("wrong Glimmer shard for {name}").into());
            }
            length += tensor.payload_bytes();
        }
        if length != header.file_len {
            return Err(format!("non-contiguous Glimmer shard {file}").into());
        }
        shards.push((path, file, header));
    }
    if !original.is_empty() {
        return Err("incomplete Glimmer index".into());
    }
    config.validate_tensors(shards.iter().flat_map(|(_, _, header)| {
        header
            .tensors
            .iter()
            .map(|(k, v)| (k.as_str(), v.dtype.as_str(), v.shape.as_slice()))
    }))?;
    fs::create_dir(out)?;
    // The publisher can verify and pre-upload each immutable shard before
    // allowing us to create the next one. EOF is a failed publication.
    let stream = std::env::var_os("GLIMMER_Q8_STREAM").is_some();
    let mut weight_map = BTreeMap::new();
    let mut total_size = 0;
    for (path, file, header) in shards {
        eprintln!("Packing {file}");
        let (table, size) = convert(path, &header, &out.join(file), retain_residual_writers)?;
        if stream {
            println!("{file}");
            std::io::stdout().flush()?;
            let mut ack = String::new();
            std::io::stdin().read_line(&mut ack)?;
            if ack != format!("{file}\n") || out.join(file).try_exists()? {
                return Err(format!("unacknowledged Glimmer Q8 shard {file}").into());
            }
        }
        for name in table.as_object().unwrap().keys() {
            if weight_map.insert(name.clone(), file).is_some() {
                return Err(format!("duplicate packed tensor {name}").into());
            }
        }
        total_size += size;
    }
    base.ensure_unchanged()?;
    let index = json!({"metadata":{"total_size":total_size}, "weight_map":weight_map});
    fs::write(out.join(INDEX), serde_json::to_vec_pretty(&index)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frozen_layout_has_exact_matrix_count_and_aligned_rows() {
        use core_llm::glimmer::Tier;
        let dense: Value = serde_json::from_str(include_str!(
            "../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let dense = Config::parse(&dense).unwrap();
        assert_eq!(dense.tier(), Tier::Bf16);
        let mut counts = [0; 2];
        for (name, (_, shape)) in dense.tensors() {
            let pack = packed(&name, &shape, false);
            if !crate::MLX {
                assert_eq!(pack, name.contains(".mlp.") && shape == [19_968, 6_656]);
            }
            counts[usize::from(pack)] += 1;
            if pack {
                assert_eq!(shape[1] % 64, 0);
            }
        }
        assert_eq!(counts, if crate::MLX { [718, 718] } else { [1332, 104] });
        for key in ["lm_head.weight", "model.language_model.embed_tokens.weight"] {
            assert_eq!(packed(key, &[202048, 6656], false), crate::MLX);
        }
    }

    #[test]
    fn mlx_v3_retains_exact_decoder_residual_writers() {
        assert!(!retain_residual_writers(None).unwrap());
        assert!(retain_residual_writers(Some("unknown")).is_err());
        if !crate::MLX {
            assert!(retain_residual_writers(Some(MLX_V3)).is_err());
            return;
        }
        assert!(retain_residual_writers(Some(MLX_V3)).unwrap());
        let dense: Value = serde_json::from_str(include_str!(
            "../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let dense = Config::parse(&dense).unwrap();
        let mut retained = 0;
        let mut count = [0; 2];
        let mut bytes = 0;
        for (name, (_, shape)) in dense.tensors() {
            let previous = packed(&name, &shape, false);
            let v3 = packed(&name, &shape, true);
            if previous != v3 {
                assert!(previous && !v3);
                assert!(name.starts_with("model.language_model.layers."));
                assert!(
                    name.ends_with(".self_attn.o_proj.weight")
                        || name.ends_with(".mlp.down_proj.weight")
                );
                retained += 1;
            }
            count[usize::from(v3)] += 1;
            let values = shape.iter().product::<usize>() as u64;
            bytes += if v3 {
                values + 2 * affine_plane_bytes(values)
            } else {
                2 * values
            };
        }
        assert_eq!(retained, 104);
        assert_eq!(count, [822, 614]);
        assert_eq!(bytes, 40_852_170_752);
    }

    #[test]
    fn streamed_mlx_v3_preserves_residual_writer_bytes() {
        if !crate::MLX {
            return;
        }
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("input.safetensors");
        let output = temp.path().join("output.safetensors");
        let names = [
            "model.language_model.layers.0.self_attn.o_proj.weight",
            "model.language_model.layers.51.mlp.down_proj.weight",
        ];
        let values: Vec<u8> = (0..256).map(|n| n as u8).collect();
        let header = json!({(names[0]): {"shape":[1,64], "dtype":"BF16", "data_offsets":[0,128]},
                            (names[1]): {"shape":[1,64], "dtype":"BF16", "data_offsets":[128,256]}});
        let mut encoded = serde_json::to_vec(&header).unwrap();
        encoded.resize(encoded.len().next_multiple_of(8), b' ');
        let mut source = (encoded.len() as u64).to_le_bytes().to_vec();
        source.extend(encoded);
        source.extend(&values);
        fs::write(&input, source).unwrap();
        let header = inspect_safetensors_header(&input).unwrap();
        let (table, size) = convert(&input, &header, &output, true).unwrap();
        assert_eq!(size, 256);
        assert_eq!(table.as_object().unwrap().len(), 2);
        let raw = fs::read(&output).unwrap();
        let start = 8 + u64::from_le_bytes(raw[..8].try_into().unwrap()) as usize;
        for (i, &name) in names.iter().enumerate() {
            assert_eq!(table[name]["dtype"], "BF16");
            let offset = table[name]["data_offsets"][0].as_u64().unwrap() as usize;
            assert_eq!(
                &raw[start + offset..start + offset + 128],
                &values[i * 128..(i + 1) * 128]
            );
        }
    }

    #[test]
    fn streamed_rows_match_one_pack_including_last_partial_chunk_and_retained_bias() {
        let temp = tempfile::tempdir().unwrap();
        let input = temp.path().join("input.safetensors");
        let output = temp.path().join("output.safetensors");
        let values: Vec<_> = (0..CHUNK_VALUES + 128)
            .map(|v| bf16::from_f32(((v * 17) % 233) as f32 - 120.))
            .collect();
        let n = values.len() * 2;
        let key = "model.language_model.layers.0.mlp.up_proj.weight";
        let bias = "model.vision_tower.layers.0.attn.q_proj.bias";
        let header = json!({
            (key): {"shape":[values.len()/128,128], "dtype":"BF16", "data_offsets":[0,n]},
            (bias): {"shape":[2], "dtype":"BF16", "data_offsets":[n,n+4]}
        });
        let mut encoded = serde_json::to_vec(&header).unwrap();
        encoded.resize(encoded.len().next_multiple_of(8), b' ');
        let mut bytes = (encoded.len() as u64).to_le_bytes().to_vec();
        bytes.extend(encoded);
        bytes.extend(values.iter().flat_map(|x| x.to_le_bytes()));
        bytes.extend([5, 6, 7, 8]);
        fs::write(&input, bytes).unwrap();
        let mut header = inspect_safetensors_header(&input).unwrap();
        let (layout, size) = convert(&input, &header, &output, false).unwrap();
        let mut expected = crate::pack(&values, 128).unwrap().concat();
        expected.extend([5, 6, 7, 8]);
        let bytes = fs::read(&output).unwrap();
        let start = 8 + u64::from_le_bytes(bytes[..8].try_into().unwrap()) as usize;
        assert_eq!(size as usize, expected.len());
        assert_eq!(&bytes[start..], &expected);
        assert_eq!(
            serde_json::from_slice::<Value>(&bytes[8..start]).unwrap(),
            layout
        );
        assert_eq!(layout[key]["data_offsets"][0], 0);
        assert_eq!(layout[bias]["dtype"], "BF16");
        header.tensors.get_mut(key).unwrap().shape[1] = 96;
        assert!(super::layout(&header, false).is_err());
    }
}
