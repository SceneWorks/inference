//! Shared contract for the official BF16 snapshot and the SceneWorks MLX-affine derivatives.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use gen_core::runtime::ArtifactSeal;
use gen_core::safetensors_shards::{
    resolve_indexed_safetensors_shards, snapshot_shard_roots, ResolvedShardPath,
};
use gen_core::weightsmeta::{safetensors_path_tensor_headers, Dtype, SafetensorsTensorHeader};
use gen_core::{Error, Quant, Result};

pub const BF16_SOURCE_REPO: &str = "ideogram-ai/Ideogram-4.6-dev";
pub const BF16_SOURCE_REVISION: &str = "3293483fef40536b15b2edbb9696ecb870432493";
pub const AFFINE_GROUP_SIZE: usize = 64;
pub const TRANSFORMER_COMPONENT: &str = "transformer";
pub const TEXT_ENCODER_COMPONENT: &str = "text_encoder";
pub const LICENSE_FILE: &str = "model_licenses/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL";
pub const NOTICE_FILE: &str = "Notice";
/// Optional LoadSpec directory slot for admitting pack-level metadata beside both components.
pub const AFFINE_PACK_COMPONENT: &str = "ideogram_4_6_affine_pack";
pub const PACK_MANIFEST: &str = "ideogram-affine-pack.json";
pub const MODIFIED_NOTICE: &str =
    "SceneWorks modified this file for its Ideogram 4.6 Dev affine weight conversion.";

mod pack;
mod source;
pub use pack::{bind_runtime_pack, pack_dev_snapshot, verify_dev_pack, RuntimeAffinePack};
pub use source::{
    bind_bf16_file, bind_file, bind_magic_prompt_files, pinned_bf16_file, verify_file_identity,
    verify_source_files, PinnedSourceFile, CONVERSION_SOURCE_FILES, MAGIC_PROMPT_SOURCE_FILES,
    SHARED_SOURCE_FILES,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineTier {
    Q4,
    Q8,
}

impl AffineTier {
    pub const fn from_quant(quant: Quant) -> Option<Self> {
        match quant {
            Quant::Q4 => Some(Self::Q4),
            Quant::Q8 => Some(Self::Q8),
            _ => None,
        }
    }

    pub const fn bits(self) -> usize {
        match self {
            Self::Q4 => 4,
            Self::Q8 => 8,
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Q4 => "q4",
            Self::Q8 => "q8",
        }
    }

    /// Identifies the deterministic CPU conversion and its selected affine width.
    pub const fn conversion_id(self) -> &'static str {
        match self {
            Self::Q4 => "ideogram-4-6-affine-cpu-g64-v1-q4",
            Self::Q8 => "ideogram-4-6-affine-cpu-g64-v1-q8",
        }
    }

    pub fn component_subdir(self, component: AffineComponent) -> PathBuf {
        Path::new(self.label()).join(component.id())
    }

    pub fn packed_shapes(self, rows: usize, cols: usize) -> Result<([usize; 2], [usize; 2])> {
        if rows == 0 || cols == 0 || !cols.is_multiple_of(AFFINE_GROUP_SIZE) {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 {}: cannot pack [{rows}, {cols}] at group size {AFFINE_GROUP_SIZE}",
                self.label()
            )));
        }
        Ok((
            [rows, cols / (32 / self.bits())],
            [rows, cols / AFFINE_GROUP_SIZE],
        ))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AffineComponent {
    Transformer,
    TextEncoder,
}

impl AffineComponent {
    pub const ALL: [Self; 2] = [Self::Transformer, Self::TextEncoder];

    pub const fn id(self) -> &'static str {
        match self {
            Self::Transformer => TRANSFORMER_COMPONENT,
            Self::TextEncoder => TEXT_ENCODER_COMPONENT,
        }
    }

    pub const fn stem(self) -> &'static str {
        match self {
            Self::Transformer => "diffusion_pytorch_model",
            Self::TextEncoder => "model",
        }
    }

    pub const fn index_name(self) -> &'static str {
        match self {
            Self::Transformer => "diffusion_pytorch_model.safetensors.index.json",
            Self::TextEncoder => "model.safetensors.index.json",
        }
    }

    pub const fn dense_tensor_count(self) -> usize {
        match self {
            Self::Transformer => 249,
            Self::TextEncoder => 497,
        }
    }

    pub const fn packed_matrix_count(self) -> usize {
        match self {
            Self::Transformer => 280,
            Self::TextEncoder => 252,
        }
    }

    /// Only the split DiT linears and Qwen language linears have packed readers in this route.
    pub fn should_pack(self, base: &str) -> bool {
        match self {
            Self::Transformer => {
                matches!(
                    base,
                    "input_proj"
                        | "llm_cond_proj"
                        | "t_embedding.mlp_in"
                        | "t_embedding.mlp_out"
                        | "adaln_proj"
                        | "ref_latent_proj"
                        | "final_layer.adaln_modulation"
                        | "final_layer.linear"
                ) || block_member(base, "layers.", 34).is_some_and(|leaf| {
                    matches!(
                        leaf,
                        "attention.to_q"
                            | "attention.to_k"
                            | "attention.to_v"
                            | "attention.to_out.0"
                            | "feed_forward.w1"
                            | "feed_forward.w2"
                            | "feed_forward.w3"
                            | "adaln_modulation"
                    )
                })
            }
            Self::TextEncoder => {
                block_member(base, "language_model.layers.", 36).is_some_and(|leaf| {
                    matches!(
                        leaf,
                        "self_attn.q_proj"
                            | "self_attn.k_proj"
                            | "self_attn.v_proj"
                            | "self_attn.o_proj"
                            | "mlp.gate_proj"
                            | "mlp.up_proj"
                            | "mlp.down_proj"
                    )
                })
            }
        }
    }

    fn required_dense_weights(self) -> &'static [&'static str] {
        match self {
            Self::Transformer => &[
                "embed_image_indicator.weight",
                "reference_latent_indicator.weight",
            ],
            Self::TextEncoder => &[
                "language_model.embed_tokens.weight",
                "visual.pos_embed.weight",
            ],
        }
    }
}

fn block_member<'a>(base: &'a str, prefix: &str, layers: usize) -> Option<&'a str> {
    let (index, leaf) = base.strip_prefix(prefix)?.split_once('.')?;
    if !index.bytes().all(|byte| byte.is_ascii_digit())
        || (index.len() > 1 && index.starts_with('0'))
    {
        return None;
    }
    let parsed = index.parse::<usize>().ok()?;
    (parsed < layers).then_some(leaf)
}

/// Resolve a pack's exact indexed shard set and corroborate the config marker against the
/// actual BF16/U32 tensor headers. The caller retains its published artifact pin/authorization.
pub fn validate_component(
    tier: AffineTier,
    component: AffineComponent,
    dir: &Path,
) -> Result<Vec<ResolvedShardPath>> {
    validate_component_with_pins(tier, component, dir, None)
}

type MemberPin<'a> = dyn FnMut(&Path) -> Result<ArtifactSeal> + 'a;

fn validate_component_with_pins(
    tier: AffineTier,
    component: AffineComponent,
    dir: &Path,
    mut pin_member: Option<&mut MemberPin<'_>>,
) -> Result<Vec<ResolvedShardPath>> {
    let roots = snapshot_shard_roots(dir)?;
    let config_path = dir.join("config.json");
    let config = read_selected_member(
        &mut pin_member,
        &config_path,
        &authorized_metadata(&config_path, &roots)?,
        read_json,
    )?;
    let marker = &config["quantization"];
    if marker["bits"].as_u64() != Some(tier.bits() as u64)
        || marker["group_size"].as_u64() != Some(AFFINE_GROUP_SIZE as u64)
    {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 {} {} requires the selected affine tier marker and group size {AFFINE_GROUP_SIZE}",
            tier.label(), component.id()
        )));
    }
    let index_path = dir.join(component.index_name());
    let index_target = authorized_metadata(&index_path, &roots)?;
    let shards = read_selected_member(&mut pin_member, &index_path, &index_target, |_| {
        resolve_indexed_safetensors_shards(dir, component.index_name(), &roots)
    })?
    .ok_or_else(|| {
        Error::Msg(format!(
            "Ideogram 4.6 {} lacks {}",
            component.id(),
            component.index_name()
        ))
    })?;
    let index = read_selected_member(&mut pin_member, &index_path, &index_target, read_json)?;
    let weights = index["weight_map"].as_object().ok_or_else(|| {
        Error::Msg(format!(
            "Ideogram 4.6 {} index lacks weight_map",
            component.id()
        ))
    })?;
    let mut headers = BTreeMap::new();
    let mut total_bytes = 0_u64;
    for shard in &shards {
        let name = shard
            .loader_path
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| Error::Msg("Ideogram 4.6 shard has no UTF-8 basename".into()))?;
        for header in read_selected_member(
            &mut pin_member,
            &shard.loader_path,
            &shard.canonical_path,
            |path| safetensors_path_tensor_headers(path),
        )? {
            if weights.get(&header.name).and_then(|entry| entry.as_str()) != Some(name) {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 {} not indexed in {name}",
                    header.name
                )));
            }
            total_bytes = total_bytes
                .checked_add(header.data_bytes)
                .ok_or_else(|| Error::Msg("Ideogram 4.6 index byte count overflow".into()))?;
            let key = header.name.clone();
            if headers.insert(key.clone(), (header, name)).is_some() {
                return Err(Error::Msg(format!("duplicate Ideogram 4.6 tensor {key}")));
            }
        }
    }
    if headers.len() != weights.len()
        || index["metadata"]["total_size"].as_u64() != Some(total_bytes)
    {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 {} index disagrees with the complete shard set",
            component.id()
        )));
    }

    let mut packed = 0;
    let mut companions = 0;
    let mut dense = 0;
    for (key, (header, shard)) in &headers {
        if let Some(base) = key
            .strip_suffix(".weight")
            .filter(|base| component.should_pack(base))
        {
            let [rows, _] = header.shape.as_slice() else {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 {key}: expected a packed matrix"
                )));
            };
            let scale = companion(&headers, base, "scales", shard)?;
            let bias = companion(&headers, base, "biases", shard)?;
            let [_, groups] = scale.shape.as_slice() else {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 {key}: invalid scale grid"
                )));
            };
            let cols = groups
                .checked_mul(AFFINE_GROUP_SIZE)
                .ok_or_else(|| Error::Msg(format!("Ideogram 4.6 {key}: logical width overflow")))?;
            let (codes, sides) = tier.packed_shapes(*rows, cols)?;
            if header.dtype != Dtype::U32
                || header.shape != codes
                || scale.shape != sides
                || scale.dtype != Dtype::BF16
                || bias.dtype != Dtype::BF16
                || bias.shape != sides
            {
                return Err(Error::Msg(format!(
                    "Ideogram 4.6 {key} does not carry the selected {} affine triple",
                    tier.label()
                )));
            }
            packed += 1;
        } else if let Some(base) = key
            .strip_suffix(".scales")
            .or_else(|| key.strip_suffix(".biases"))
        {
            if !component.should_pack(base) || !headers.contains_key(&format!("{base}.weight")) {
                return Err(Error::Msg(format!(
                    "unexpected Ideogram 4.6 affine companion {key}"
                )));
            }
            companions += 1;
        } else if header.dtype == Dtype::BF16 {
            dense += 1;
        } else {
            return Err(Error::Msg(format!(
                "unexpected Ideogram 4.6 packed tensor {key}"
            )));
        }
    }
    if packed != component.packed_matrix_count()
        || companions != 2 * packed
        || dense != component.dense_tensor_count()
        || component
            .required_dense_weights()
            .iter()
            .any(|name| !headers.contains_key(*name))
    {
        return Err(Error::Msg(format!(
            "Ideogram 4.6 {} is an incomplete affine component",
            component.id()
        )));
    }
    Ok(shards)
}

fn companion<'a>(
    headers: &'a BTreeMap<String, (SafetensorsTensorHeader, &str)>,
    base: &str,
    suffix: &str,
    owner: &str,
) -> Result<&'a SafetensorsTensorHeader> {
    let key = format!("{base}.{suffix}");
    headers
        .get(&key)
        .filter(|(_, shard)| *shard == owner)
        .map(|(header, _)| header)
        .ok_or_else(|| {
            Error::Msg(format!(
                "Ideogram 4.6 affine companion {key} is missing from {owner}"
            ))
        })
}

fn read_json(path: &Path) -> Result<serde_json::Value> {
    serde_json::from_slice(&std::fs::read(path)?)
        .map_err(|error| Error::Msg(format!("{}: {error}", path.display())))
}

fn read_selected_member<T>(
    pin_member: &mut Option<&mut MemberPin<'_>>,
    loader_path: &Path,
    canonical_path: &Path,
    read: impl FnOnce(&Path) -> Result<T>,
) -> Result<T> {
    if let Some(pin_member) = pin_member {
        let pin = pin_member(loader_path)?;
        if pin.canonical_target_path() != canonical_path {
            return Err(Error::Msg(format!(
                "Ideogram 4.6 pack member {} moved during binding",
                loader_path.display()
            )));
        }
        pin.read_unchanged(read)
    } else {
        read(canonical_path)
    }
}

fn authorized_metadata(path: &Path, roots: &[PathBuf]) -> Result<PathBuf> {
    let canonical = std::fs::canonicalize(path).map_err(|error| {
        Error::Msg(format!("Ideogram 4.6 requires {}: {error}", path.display()))
    })?;
    if !roots.iter().any(|root| canonical.starts_with(root))
        || !canonical.is_file()
        || std::fs::metadata(&canonical)?.len() > 2 * 1024 * 1024
    {
        return Err(Error::Msg(format!(
            "invalid Ideogram 4.6 metadata file {}",
            path.display()
        )));
    }
    Ok(canonical)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Map, Value};

    #[test]
    fn affine_layout_and_projections_match_the_split_dev_namespace() {
        let transformer = AffineComponent::Transformer;
        let text = AffineComponent::TextEncoder;
        assert!(transformer.should_pack("layers.33.attention.to_k"));
        assert!(transformer.should_pack("ref_latent_proj"));
        assert!(!transformer.should_pack("layers.33.attention.qkv"));
        assert!(!transformer.should_pack("reference_latent_indicator"));
        assert!(!transformer.should_pack("layers.34.attention.to_k"));
        assert!(text.should_pack("language_model.layers.35.mlp.up_proj"));
        assert!(!text.should_pack("language_model.embed_tokens"));
        assert!(!text.should_pack("visual.blocks.0.attn.qkv"));
        assert_eq!(
            AffineTier::Q4.packed_shapes(2, 128).unwrap(),
            ([2, 16], [2, 2])
        );
        assert_eq!(
            AffineTier::Q8.packed_shapes(2, 128).unwrap(),
            ([2, 32], [2, 2])
        );
        assert!(AffineTier::Q4.packed_shapes(2, 96).is_err());
    }

    #[test]
    fn official_prompt_expansion_retains_the_original_bf16_tower() {
        let config = "text_encoder/config.json";
        let weight = "text_encoder/model.safetensors";
        for path in [config, weight] {
            let file = |files: &[PinnedSourceFile]| {
                files
                    .iter()
                    .find(|file| file.path == path)
                    .map(|file| file.sha256)
            };
            assert_eq!(
                file(MAGIC_PROMPT_SOURCE_FILES),
                file(CONVERSION_SOURCE_FILES)
            );
            assert!(file(MAGIC_PROMPT_SOURCE_FILES).is_some());
            assert!(file(SHARED_SOURCE_FILES).is_none());
        }
    }

    fn write_fixture(directory: &Path, tier: AffineTier) {
        let mut header = Map::new();
        let mut weights = BTreeMap::new();
        let mut end = 0;
        let shard = "model-00001-of-00001.safetensors";
        let mut tensor = |name: String, dtype, shape: &[usize], bytes| {
            header.insert(
                name.clone(),
                json!({
                    "dtype": dtype, "shape": shape, "data_offsets": [end, end + bytes]
                }),
            );
            weights.insert(name, shard);
            end += bytes;
        };
        for index in 0..36 {
            for leaf in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let base = format!("language_model.layers.{index}.{leaf}");
                let words = 2 * tier.bits();
                tensor(format!("{base}.weight"), "U32", &[1, words], words * 4);
                tensor(format!("{base}.biases"), "BF16", &[1, 1], 2);
                tensor(format!("{base}.scales"), "BF16", &[1, 1], 2);
            }
        }
        for name in AffineComponent::TextEncoder.required_dense_weights() {
            tensor((*name).to_string(), "BF16", &[1, 64], 128);
        }
        for index in 0..495 {
            tensor(format!("dense-{index}"), "BF16", &[1], 2);
        }
        let mut header = serde_json::to_vec(&header).unwrap();
        header.resize(header.len().next_multiple_of(8), b' ');
        let mut file = (header.len() as u64).to_le_bytes().to_vec();
        file.extend(header);
        file.resize(file.len() + end, 0);
        std::fs::write(directory.join(shard), file).unwrap();
        std::fs::write(
            directory.join(AffineComponent::TextEncoder.index_name()),
            serde_json::to_vec(
                &json!({ "metadata": { "total_size": end }, "weight_map": weights }),
            )
            .unwrap(),
        )
        .unwrap();
    }

    fn set_marker(directory: &Path, tier: AffineTier) {
        std::fs::write(
            directory.join("config.json"),
            serde_json::to_vec(
                &json!({ "quantization": { "bits": tier.bits(), "group_size": 64 } }),
            )
            .unwrap(),
        )
        .unwrap();
    }

    #[test]
    fn a_forged_marker_cannot_load_q8_words_as_q4() {
        let scratch = tempfile::tempdir().unwrap();
        let directory = scratch.path();
        let component = AffineComponent::TextEncoder;
        write_fixture(directory, AffineTier::Q8);
        set_marker(directory, AffineTier::Q8);
        assert_eq!(
            validate_component(AffineTier::Q8, component, directory)
                .unwrap()
                .len(),
            1
        );
        assert!(validate_component(AffineTier::Q4, component, directory)
            .unwrap_err()
            .to_string()
            .contains("tier marker"));

        set_marker(directory, AffineTier::Q4);
        assert!(validate_component(AffineTier::Q4, component, directory)
            .unwrap_err()
            .to_string()
            .contains("selected q4 affine triple"));
        write_fixture(directory, AffineTier::Q4);
        assert_eq!(
            validate_component(AffineTier::Q4, component, directory)
                .unwrap()
                .len(),
            1
        );

        let index_path = directory.join(component.index_name());
        let mut index: Value = read_json(&index_path).unwrap();
        index["weight_map"]
            .as_object_mut()
            .unwrap()
            .remove("language_model.layers.35.mlp.down_proj.scales");
        std::fs::write(&index_path, serde_json::to_vec(&index).unwrap()).unwrap();
        assert!(validate_component(AffineTier::Q4, component, directory)
            .unwrap_err()
            .to_string()
            .contains("not indexed"));
    }
}
