//! Decoder-stack residency for Candle: hold every layer resident, or stream layers in bounded
//! windows from a re-openable safetensors source (`SW-7428` / `OPT-1`).
//!
//! Mirrors `mlx-llm`'s `residency` module using the shared [`core_llm::OffloadPolicy`] and
//! [`core_llm::StreamObservation`] contracts. Every disk read routes through
//! `crate::primitives::Weights::from_shards_without` so checkpoint
//! authentication, cooperative cancellation, load-progress accounting, GGML stored blocks, and
//! ModelOpt / native projections behave identically to resident loads.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};

use candle_core::Device;

use crate::error::{Error, Result};
use crate::primitives::Weights;

/// Canonical residency policy unified with [`core_llm::OffloadPolicy`].
pub use core_llm::OffloadPolicy as EncoderResidency;

/// Canonical loader-identity observation record shared with `core-llm` and `mlx-llm`.
pub use core_llm::StreamObservation;

/// Where a sequential Candle decoder stack re-reads layers from: a single `.safetensors` file, a
/// sharded snapshot directory, or a directory paired with an explicit validated shard inventory.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamedWeightsSource {
    /// A single `.safetensors` file.
    File(PathBuf),
    /// A directory containing one or more `*.safetensors` shards (honoring
    /// `model.safetensors.index.json` when present to avoid opening unrelated shards).
    Dir(PathBuf),
    /// A directory paired with an explicit pre-validated direct-shard inventory (e.g. SenseNova
    /// Loop release shards or Qwen4 non-lookup weight shards). Only shards in `shards` may ever
    /// be opened; any index entry outside `shards` or using path traversal is refused before I/O.
    ValidatedDir { dir: PathBuf, shards: Vec<PathBuf> },
}

/// Source-compatibility alias matching `mlx_llm::residency::WeightsSource`.
pub type WeightsSource = StreamedWeightsSource;

impl From<core_llm::WeightsSource> for StreamedWeightsSource {
    fn from(source: core_llm::WeightsSource) -> Self {
        match source {
            core_llm::WeightsSource::Dir(dir) => Self::Dir(dir),
            core_llm::WeightsSource::File(file) => Self::File(file),
        }
    }
}

impl From<&core_llm::WeightsSource> for StreamedWeightsSource {
    fn from(source: &core_llm::WeightsSource) -> Self {
        match source {
            core_llm::WeightsSource::Dir(dir) => Self::Dir(dir.clone()),
            core_llm::WeightsSource::File(file) => Self::File(file.clone()),
        }
    }
}

/// Extract the 0-based physical decoder layer index from a checkpoint tensor key such as
/// `model.layers.12.self_attn.q_proj.weight`, `model.language_model.layers.3.mlp.down_proj.weight`,
/// `language_model.model.layers.0.input_layernorm.weight`, or StarVector-1B's
/// `model.svg_transformer.transformer.h.0.ln_1.weight`. Returns `None` for non-decoder-layer keys
/// (`embed_tokens`, `norm`, `lm_head`, `mtp.*`, vision/audio towers, etc.).
pub(crate) fn layer_index_of(key: &str) -> Option<usize> {
    if key.starts_with("mtp.")
        || key.starts_with("vision_tower.")
        || key.starts_with("vision_model.")
        || key.starts_with("visual.")
        || key.starts_with("model.visual.")
        || key.starts_with("model.vision_tower.")
        || key.starts_with("model.image_encoder.")
        || key.starts_with("model.vision_embedder.")
        || key.starts_with("model.audio_embedder.")
    {
        return None;
    }
    let rest = key
        .split_once(".layers.")
        .map(|(_, r)| r)
        .or_else(|| key.strip_prefix("layers."))
        .or_else(|| key.split_once(".transformer.h.").map(|(_, r)| r))
        .or_else(|| key.strip_prefix("transformer.h."))?;
    let idx = rest.split('.').next()?;
    idx.parse::<usize>().ok()
}

fn direct_safetensors_shards(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut shards: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    if shards.is_empty() {
        return Err(Error::Msg(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    shards.sort();
    Ok(shards)
}

fn validate_direct_shard_filename<'a>(index_path: &Path, raw: &'a str) -> Result<&'a OsStr> {
    if raw.is_empty() || raw.contains('/') || raw.contains('\\') {
        return Err(Error::Config(format!(
            "invalid shard path `{raw}` in {}",
            index_path.display()
        )));
    }
    let rel = Path::new(raw);
    let mut comps = rel.components();
    let name = match (comps.next(), comps.next()) {
        (Some(Component::Normal(name)), None) => name,
        _ => {
            return Err(Error::Config(format!(
                "invalid shard path `{raw}` in {}",
                index_path.display()
            )));
        }
    };
    if rel.extension().and_then(|s| s.to_str()) != Some("safetensors") {
        return Err(Error::Config(format!(
            "non-safetensors shard `{raw}` in {}",
            index_path.display()
        )));
    }
    Ok(name)
}

#[derive(Clone, Debug)]
struct IndexedShardPlan {
    layer_shards: BTreeMap<usize, Vec<PathBuf>>,
    missing_layer_error: BTreeMap<usize, String>,
}

/// Pre-resolved, validated shard inventory and per-layer shard map for a [`StreamedWeightsSource`].
///
/// Resolved once when opening a sequential stack so per-layer streaming never repeats `read_dir`
/// or `model.safetensors.index.json` JSON parsing on every layer of every token.
#[derive(Clone, Debug)]
pub(crate) struct ShardPlan {
    pub(crate) glimmer: Option<std::sync::Arc<crate::models::glimmer_source::Source>>,
    all_shards: Vec<PathBuf>,
    indexed: Option<IndexedShardPlan>,
    pins: Option<core_llm::PreparedSourcePins>,
}

impl ShardPlan {
    /// Reuse the exact verified source identities. Re-pinning from paths
    /// here would trust a replacement between load and the first forward.
    pub(crate) fn bind_seals(&mut self, seals: &[core_llm::SourceSeal]) -> Result<()> {
        let pins = core_llm::PreparedSourcePins::from_parts(
            true,
            true,
            seals
                .iter()
                .map(|s| (s.loader_path().to_owned(), s.clone()))
                .collect(),
        );
        for shard in &self.all_shards {
            Self::check_shard(&pins, shard)?;
        }
        self.pins = Some(pins);
        Ok(())
    }

    fn check_shard(pins: &core_llm::PreparedSourcePins, path: &Path) -> Result<()> {
        pins.get(path)
            .ok_or_else(|| Error::Config(format!("missing verified shard {}", path.display())))?
            .ensure_unchanged()
            .map_err(|e| Error::Unsupported(e.to_string()))
    }

    /// Resolve the validated shard list needed for physical decoder `layer_idx` from cache.
    pub(crate) fn shards_for_layer(&self, layer_idx: usize) -> Result<&[PathBuf]> {
        if let Some(indexed) = &self.indexed {
            if let Some(msg) = indexed.missing_layer_error.get(&layer_idx) {
                return Err(Error::Config(msg.clone()));
            }
            if let Some(shards) = indexed.layer_shards.get(&layer_idx) {
                if !shards.is_empty() {
                    return Ok(shards.as_slice());
                }
            }
        }
        Ok(self.all_shards.as_slice())
    }

    /// Open only the shard(s) and non-table tensors belonging to physical decoder `layer_idx` onto
    /// `device` using the pre-resolved shard map.
    pub(crate) fn open_for_layer(&self, layer_idx: usize, device: &Device) -> Result<Weights> {
        let shards = self.shards_for_layer(layer_idx)?;
        let check = || -> Result<()> {
            if let Some(pins) = self.pins.as_ref() {
                for shard in shards {
                    Self::check_shard(pins, shard)?;
                }
            }
            Ok(())
        };
        let keep =
            |k: &str| layer_index_of(k) == Some(layer_idx) && !core_llm::qwen4::is_table_tensor(k);
        check()?;
        let read = if let Some(source) = &self.glimmer {
            if self.pins.is_none() {
                return Err(Error::Config("unsealed Glimmer layer".into()));
            }
            source.read_layer(device, layer_idx)
        } else {
            Weights::from_shards_without(shards.to_vec(), device, &|k| !keep(k))
        };
        // Check even on a read failure, before a layer can update any KV.
        check()?;
        read
    }
}

fn validate_allowed_inventory(
    dir: &Path,
    allowed_shards: &[PathBuf],
) -> Result<BTreeMap<OsString, PathBuf>> {
    if allowed_shards.is_empty() {
        return Err(Error::Msg(format!(
            "no .safetensors files in {}",
            dir.display()
        )));
    }
    let mut allowed_by_name: BTreeMap<OsString, PathBuf> = BTreeMap::new();
    for shard in allowed_shards {
        let Some(file_name) = shard.file_name() else {
            return Err(Error::Config(format!(
                "invalid shard path `{}` in inventory",
                shard.display()
            )));
        };
        if shard.parent() != Some(dir)
            || shard.extension().and_then(|s| s.to_str()) != Some("safetensors")
        {
            return Err(Error::Config(format!(
                "shard `{}` is not a direct .safetensors file in {}",
                shard.display(),
                dir.display()
            )));
        }
        allowed_by_name.insert(file_name.to_os_string(), shard.clone());
    }
    Ok(allowed_by_name)
}

impl StreamedWeightsSource {
    /// Resolve and cache the validated shard inventory and per-layer shard map once at open time.
    pub(crate) fn resolve_shard_plan(&self) -> Result<ShardPlan> {
        match self {
            Self::File(p) => Ok(ShardPlan {
                all_shards: vec![p.clone()],
                indexed: None,
                pins: None,
                glimmer: None,
            }),
            Self::Dir(dir) => {
                let allowed = direct_safetensors_shards(dir)?;
                Self::resolve_dir_plan(dir, &allowed, false)
            }
            Self::ValidatedDir { dir, shards } => Self::resolve_dir_plan(dir, shards, true),
        }
    }

    fn resolve_dir_plan(
        dir: &Path,
        allowed_shards: &[PathBuf],
        strict_inventory: bool,
    ) -> Result<ShardPlan> {
        let allowed_by_name = validate_allowed_inventory(dir, allowed_shards)?;
        let index_path = dir.join("model.safetensors.index.json");
        let indexed = if index_path.symlink_metadata().is_ok() {
            let text = std::fs::read_to_string(&index_path)?;
            let parsed: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| Error::Config(format!("parse {}: {e}", index_path.display())))?;
            let weight_map = parsed
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "{}: missing or non-object `weight_map`",
                        index_path.display()
                    ))
                })?;
            let mut layer_shard_sets: BTreeMap<usize, BTreeSet<PathBuf>> = BTreeMap::new();
            let mut missing_layer_error: BTreeMap<usize, String> = BTreeMap::new();
            for (key, shard_val) in weight_map {
                let file = shard_val.as_str().ok_or_else(|| {
                    Error::Config(format!(
                        "{}: non-string shard entry for `{key}`",
                        index_path.display()
                    ))
                })?;
                let file_name = validate_direct_shard_filename(&index_path, file)?;
                let resolved = allowed_by_name.get(file_name);
                if core_llm::qwen4::is_table_tensor(key) {
                    continue;
                }
                match resolved {
                    Some(allowed) => {
                        if let Some(idx) = layer_index_of(key) {
                            layer_shard_sets
                                .entry(idx)
                                .or_default()
                                .insert(allowed.clone());
                        }
                    }
                    None => {
                        let msg = format!(
                            "{}: shard `{file}` for `{key}` is outside the validated shard inventory",
                            index_path.display()
                        );
                        if strict_inventory {
                            return Err(Error::Config(msg));
                        }
                        if let Some(idx) = layer_index_of(key) {
                            missing_layer_error.entry(idx).or_insert(msg);
                        }
                    }
                }
            }
            let layer_shards = layer_shard_sets
                .into_iter()
                .map(|(idx, set)| (idx, set.into_iter().collect()))
                .collect();
            Some(IndexedShardPlan {
                layer_shards,
                missing_layer_error,
            })
        } else {
            None
        };
        Ok(ShardPlan {
            all_shards: allowed_shards.to_vec(),
            indexed,
            pins: None,
            glimmer: None,
        })
    }

    /// Classify `path` as [`Self::Dir`] when it is a directory, else [`Self::File`].
    pub fn from_path(path: impl AsRef<Path>) -> Self {
        Self::from(core_llm::WeightsSource::from_path(path))
    }

    /// Construct a [`Self::ValidatedDir`] restricting shard selection strictly to `shards`.
    pub fn validated_dir(dir: impl Into<PathBuf>, mut shards: Vec<PathBuf>) -> Self {
        shards.sort();
        shards.dedup();
        Self::ValidatedDir {
            dir: dir.into(),
            shards,
        }
    }

    /// Snapshot directory path if this source is directory-backed.
    pub fn dir(&self) -> Option<&Path> {
        match self {
            Self::File(_) => None,
            Self::Dir(dir) | Self::ValidatedDir { dir, .. } => Some(dir.as_path()),
        }
    }

    /// Resolve all shards backing this source (validating direct-shard inventory without reading
    /// tensor payload bytes).
    pub(crate) fn shards(&self) -> Result<Vec<PathBuf>> {
        match self {
            Self::File(p) => Ok(vec![p.clone()]),
            Self::Dir(d) => direct_safetensors_shards(d),
            Self::ValidatedDir { shards, .. } => {
                if shards.is_empty() {
                    return Err(Error::Msg("validated shard inventory is empty".into()));
                }
                Ok(shards.clone())
            }
        }
    }

    /// Collect all tensor names across this source's safetensors headers (header-only I/O; zero
    /// tensor payloads read).
    pub(crate) fn header_keys(&self) -> Result<BTreeSet<String>> {
        let mut keys = BTreeSet::new();
        for shard in self.shards()? {
            let header = crate::provider::read_safetensors_header(&shard)?;
            for (name, _) in header {
                if name != "__metadata__" {
                    keys.insert(name);
                }
            }
        }
        Ok(keys)
    }

    /// Open only non-layer trunk tensors (embeddings, final norm, LM head, optional MTP / vision)
    /// onto `device`.
    #[allow(dead_code)]
    pub(crate) fn open_non_layer(&self, device: &Device) -> Result<Weights> {
        self.open_non_layer_excluding(device, |_| false)
    }

    /// Like [`Self::open_non_layer`], additionally skipping any tensor where `extra_skip(name)` is
    /// true (e.g. staged vision towers or excluded MTP heads).
    pub(crate) fn open_non_layer_excluding(
        &self,
        device: &Device,
        extra_skip: impl Fn(&str) -> bool,
    ) -> Result<Weights> {
        let keep = |k: &str| {
            layer_index_of(k).is_none() && !core_llm::qwen4::is_table_tensor(k) && !extra_skip(k)
        };
        self.open_filtered(device, &keep)
    }

    /// Open only the shard(s) and non-table tensors belonging to physical decoder layer
    /// `layer_idx` onto `device`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_for_layer(&self, layer_idx: usize, device: &Device) -> Result<Weights> {
        self.resolve_shard_plan()?.open_for_layer(layer_idx, device)
    }

    fn open_filtered(&self, device: &Device, selected: &dyn Fn(&str) -> bool) -> Result<Weights> {
        match self {
            Self::File(p) => {
                Weights::from_shards_without(vec![p.clone()], device, &|k| !selected(k))
            }
            Self::Dir(dir) => {
                let allowed = direct_safetensors_shards(dir)?;
                Self::open_dir_filtered_with_inventory(dir, &allowed, false, device, selected)
            }
            Self::ValidatedDir { dir, shards } => {
                Self::open_dir_filtered_with_inventory(dir, shards, true, device, selected)
            }
        }
    }

    fn open_dir_filtered_with_inventory(
        dir: &Path,
        allowed_shards: &[PathBuf],
        strict_inventory: bool,
        device: &Device,
        selected: &dyn Fn(&str) -> bool,
    ) -> Result<Weights> {
        let allowed_by_name = validate_allowed_inventory(dir, allowed_shards)?;

        let index_path = dir.join("model.safetensors.index.json");
        if index_path.symlink_metadata().is_ok() {
            let text = std::fs::read_to_string(&index_path)?;
            let parsed: serde_json::Value = serde_json::from_str(&text)
                .map_err(|e| Error::Config(format!("parse {}: {e}", index_path.display())))?;
            let weight_map = parsed
                .get("weight_map")
                .and_then(|v| v.as_object())
                .ok_or_else(|| {
                    Error::Config(format!(
                        "{}: missing or non-object `weight_map`",
                        index_path.display()
                    ))
                })?;
            let mut shards = BTreeSet::new();
            for (key, shard_val) in weight_map {
                let file = shard_val.as_str().ok_or_else(|| {
                    Error::Config(format!(
                        "{}: non-string shard entry for `{key}`",
                        index_path.display()
                    ))
                })?;
                let file_name = validate_direct_shard_filename(&index_path, file)?;
                let resolved = allowed_by_name.get(file_name);
                if selected(key) {
                    let allowed = resolved.ok_or_else(|| {
                        Error::Config(format!(
                            "{}: shard `{file}` for `{key}` is outside the validated shard inventory",
                            index_path.display()
                        ))
                    })?;
                    shards.insert(allowed.clone());
                } else if strict_inventory
                    && resolved.is_none()
                    && !core_llm::qwen4::is_table_tensor(key)
                {
                    return Err(Error::Config(format!(
                        "{}: shard `{file}` for `{key}` is outside the validated shard inventory",
                        index_path.display()
                    )));
                }
            }
            if !shards.is_empty() {
                let shard_vec: Vec<PathBuf> = shards.into_iter().collect();
                return Weights::from_shards_without(shard_vec, device, &|k| !selected(k));
            }
        }
        Weights::from_shards_without(allowed_shards.to_vec(), device, &|k| !selected(k))
    }
}

/// RAII teardown synchronizer for one sequential Candle layer pass so device-allocated temporary
/// layer weights are synchronized and returned to the allocator even on early error returns.
pub(crate) struct PassSyncGuard<'a> {
    device: &'a Device,
    finished: bool,
}

impl<'a> PassSyncGuard<'a> {
    pub(crate) fn new(device: &'a Device) -> Self {
        Self {
            device,
            finished: false,
        }
    }

    pub(crate) fn sync_window(&self) -> Result<()> {
        if !self.device.is_cpu() {
            use candle_layers::gen_core::exec_policy::ExecPolicy as _;
            candle_layers::exec_policy::CandleExecPolicy::new(self.device.clone())
                .synchronize()
                .map_err(|e| Error::Msg(e.to_string()))?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        self.finished = true;
        if !self.device.is_cpu() {
            use candle_layers::gen_core::exec_policy::ExecPolicy as _;
            candle_layers::exec_policy::CandleExecPolicy::new(self.device.clone())
                .synchronize()
                .map_err(|e| Error::Msg(e.to_string()))?;
        }
        Ok(())
    }
}

impl Drop for PassSyncGuard<'_> {
    fn drop(&mut self) {
        if !self.finished && !self.device.is_cpu() {
            use candle_layers::gen_core::exec_policy::ExecPolicy as _;
            let _ = candle_layers::exec_policy::CandleExecPolicy::new(self.device.clone())
                .synchronize();
        }
    }
}

/// Single-owner sequential layer execution helper shared across every Candle decoder
/// (`Qwen35Model`, `CausalLm`, `StarCoder2`, `StarVector`).
///
/// Opens only the shard(s) and tensors for `physical` from the pre-resolved [`ShardPlan`], builds
/// the transient layer onto `device`, records `observation.record_layer()`, runs `forward`, drops
/// the layer and its weight view, records `observation.record_drain()`, and synchronizes on window
/// boundaries.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_streamed_layer<L, R>(
    plan: &ShardPlan,
    device: &Device,
    physical: usize,
    observation: &StreamObservation,
    sync_guard: &PassSyncGuard<'_>,
    flush_window: bool,
    build: impl FnOnce(&mut Weights) -> Result<L>,
    forward: impl FnOnce(&L) -> Result<R>,
) -> Result<R> {
    let mut view = plan.open_for_layer(physical, device)?;
    let layer = build(&mut view)?;
    // Drop the raw view immediately after building the layer so fused/quantized source tensors
    // are not held alongside the materialized layer during its forward.
    view.release_blocks();
    drop(view);
    observation.record_layer();
    let result = forward(&layer);
    drop(layer);
    observation.record_drain();
    if flush_window {
        sync_guard.sync_window()?;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_index_of_matches_decoder_layers_and_excludes_vision_and_mtp() {
        assert_eq!(
            layer_index_of("model.vision_tower.layers.0.attn.q_proj.weight"),
            None
        );
        assert_eq!(
            layer_index_of("model.layers.0.self_attn.q_proj.weight"),
            Some(0)
        );
        assert_eq!(
            layer_index_of("model.language_model.layers.49.mlp.down_proj.weight"),
            Some(49)
        );
        assert_eq!(
            layer_index_of("language_model.model.layers.12.input_layernorm.weight"),
            Some(12)
        );
        assert_eq!(
            layer_index_of(
                "model.svg_transformer.transformer.model.layers.7.self_attn.q_proj.weight"
            ),
            Some(7)
        );
        assert_eq!(
            layer_index_of("model.svg_transformer.transformer.h.5.ln_1.weight"),
            Some(5)
        );
        assert_eq!(layer_index_of("mtp.layers.0.self_attn.q_proj.weight"), None);
        assert_eq!(
            layer_index_of("vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"),
            None
        );
        assert_eq!(
            layer_index_of("vision_model.encoder.layers.0.self_attn.q_proj.weight"),
            None
        );
        assert_eq!(layer_index_of("visual.blocks.0.attn.qkv.weight"), None);
        assert_eq!(
            layer_index_of("visual.layers.0.self_attn.q_proj.weight"),
            None
        );
        assert_eq!(
            layer_index_of(
                "model.image_encoder.visual_encoder.encoder.layers.0.self_attn.q_proj.weight"
            ),
            None
        );
        assert_eq!(layer_index_of("model.embed_tokens.weight"), None);
        assert_eq!(layer_index_of("lm_head.weight"), None);
    }

    fn write_minimal_safetensors(path: &Path, tensors: &[(&str, &str, &[usize], usize)]) {
        let mut header = serde_json::Map::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, nbytes) in tensors {
            let end = offset + nbytes;
            header.insert(
                name.to_string(),
                serde_json::json!({
                    "dtype": dtype,
                    "shape": shape,
                    "data_offsets": [offset, end],
                }),
            );
            offset = end;
        }
        let header_bytes = serde_json::to_vec(&serde_json::Value::Object(header)).unwrap();
        let mut out = Vec::with_capacity(8 + header_bytes.len() + offset);
        out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
        out.extend_from_slice(&header_bytes);
        out.resize(out.len() + offset, 0u8);
        std::fs::write(path, out).unwrap();
    }

    #[test]
    fn glimmer_streamed_layer_refuses_same_shape_replacement() {
        let root = tempfile::tempdir().unwrap();
        let path = root.path().join("model.safetensors");
        let key = "model.language_model.layers.0.self_attn.q_proj.weight";
        write_minimal_safetensors(&path, &[(key, "BF16", &[2, 2], 8)]);
        let mut plan = StreamedWeightsSource::validated_dir(root.path(), vec![path.clone()])
            .resolve_shard_plan()
            .unwrap();
        assert!(plan.bind_seals(&[]).is_err());
        plan.bind_seals(&[core_llm::SourceSeal::pin(&path).unwrap()])
            .unwrap();
        assert!(plan.open_for_layer(0, &Device::Cpu).unwrap().contains(key));
        let mut bytes = std::fs::read(&path).unwrap();
        *bytes.last_mut().unwrap() = 1;
        std::fs::rename(&path, root.path().join("old")).unwrap();
        std::fs::write(&path, bytes).unwrap();
        let err = plan.open_for_layer(0, &Device::Cpu).unwrap_err();
        assert!(matches!(
            crate::error::to_core(err),
            core_llm::Error::Unsupported(_)
        ));
    }

    #[test]
    fn qwen4_table_only_shard_excluded_from_validated_dir_allows_layer_1_and_strips_table_tensors()
    {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("qwen4_snapshot");
        std::fs::create_dir_all(&dir).unwrap();
        let shard_weights = dir.join("model-00001-of-00002.safetensors");
        let shard_table_only = dir.join("model-00002-of-00002.safetensors");
        write_minimal_safetensors(
            &shard_weights,
            &[
                (
                    "model.language_model.embed_tokens.weight",
                    "F32",
                    &[2, 2],
                    16,
                ),
                (
                    "model.language_model.layers.1.self_attn.q_proj.weight",
                    "F32",
                    &[2, 2],
                    16,
                ),
                (
                    "model.language_model.layers.1.ple.key_proj.weight",
                    "F32",
                    &[2, 2],
                    16,
                ),
                (
                    "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                    "F32",
                    &[2],
                    8,
                ),
            ],
        );
        // Deliberately write garbage in the table-only shard (excluded from validated inventory):
        // sequential loading must neither refuse it in the index nor attempt to open it.
        std::fs::write(&shard_table_only, b"not-a-safetensors-file").unwrap();

        let index_path = dir.join("model.safetensors.index.json");
        let index = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.language_model.layers.1.self_attn.q_proj.weight": "model-00001-of-00002.safetensors",
                "model.language_model.layers.1.ple.key_proj.weight": "model-00001-of-00002.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.layer_multipliers": "model-00001-of-00002.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00002-of-00002.safetensors",
            }
        });
        std::fs::write(&index_path, index.to_string()).unwrap();

        let validated = StreamedWeightsSource::validated_dir(&dir, vec![shard_weights.clone()]);
        let trunk = validated
            .open_non_layer(&Device::Cpu)
            .expect("table-only shard outside validated inventory must not block trunk load");
        assert!(trunk.contains("model.language_model.embed_tokens.weight"));
        assert!(
            !trunk.contains("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
        );

        let plan = validated
            .resolve_shard_plan()
            .expect("table-only shard outside validated inventory must not block shard plan");
        assert_eq!(
            plan.shards_for_layer(1).unwrap(),
            std::slice::from_ref(&shard_weights)
        );

        // Remove the index file after resolving the plan to prove layer opens use the cached plan
        // without re-reading `model.safetensors.index.json` or running `read_dir`.
        std::fs::remove_file(&index_path).unwrap();
        let layer1 = plan
            .open_for_layer(1, &Device::Cpu)
            .expect("cached shard plan must open layer 1 cleanly");
        assert!(layer1.contains("model.language_model.layers.1.self_attn.q_proj.weight"));
        assert!(layer1.contains("model.language_model.layers.1.ple.key_proj.weight"));
        assert!(
            !layer1.contains("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"),
            "layer 1 streaming must exclude Qwen4 lookup-table tensors"
        );

        // Path traversal on a table tensor entry must STILL be refused before any I/O.
        let bad_index = serde_json::json!({
            "weight_map": {
                "model.language_model.embed_tokens.weight": "model-00001-of-00002.safetensors",
                "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "../escape.safetensors",
            }
        });
        std::fs::write(&index_path, bad_index.to_string()).unwrap();
        let err = validated
            .resolve_shard_plan()
            .expect_err("path traversal on table tensor must still be refused");
        assert!(matches!(err, Error::Config(_)), "got {err:?}");
        let err_trunk = validated
            .open_non_layer(&Device::Cpu)
            .expect_err("path traversal on table tensor must still be refused on trunk load");
        assert!(matches!(err_trunk, Error::Config(_)), "got {err_trunk:?}");
    }

    #[test]
    fn streamed_index_refuses_traversal_and_unvalidated_shards_before_load() {
        let root = tempfile::tempdir().unwrap();
        let enc_dir = root.path().join("snapshot");
        let other_dir = root.path().join("other");
        std::fs::create_dir_all(&enc_dir).unwrap();
        std::fs::create_dir_all(&other_dir).unwrap();
        let valid_shard = enc_dir.join("model.safetensors");
        let extra_shard = enc_dir.join("extra.safetensors");
        let other_shard = other_dir.join("model.safetensors");
        std::fs::write(&valid_shard, b"not-a-safetensors-file").unwrap();
        std::fs::write(&extra_shard, b"not-a-safetensors-file").unwrap();
        std::fs::write(&other_shard, b"not-a-safetensors-file").unwrap();

        let validated = StreamedWeightsSource::validated_dir(&enc_dir, vec![valid_shard.clone()]);
        let unvalidated = StreamedWeightsSource::Dir(enc_dir.clone());
        let index_path = enc_dir.join("model.safetensors.index.json");

        for bad_target in [
            "../other/model.safetensors".to_string(),
            other_shard.display().to_string(),
            "sub/model.safetensors".to_string(),
            "model.bin".to_string(),
        ] {
            let index = serde_json::json!({
                "weight_map": {
                    "model.embed_tokens.weight": "model.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": bad_target,
                }
            });
            std::fs::write(&index_path, index.to_string()).unwrap();
            for source in [&validated, &unvalidated] {
                let err = source
                    .open_for_layer(0, &Device::Cpu)
                    .expect_err("malicious index path must be refused");
                assert!(matches!(err, Error::Config(_)), "got {err:?}");
                let err_non_layer = source
                    .open_non_layer(&Device::Cpu)
                    .expect_err("malicious index path must be refused");
                assert!(
                    matches!(err_non_layer, Error::Config(_)),
                    "got {err_non_layer:?}"
                );
            }
        }

        let extra_index = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "extra.safetensors",
            }
        });
        std::fs::write(&index_path, extra_index.to_string()).unwrap();
        let err = validated
            .open_for_layer(0, &Device::Cpu)
            .expect_err("shard outside validated inventory must be refused");
        assert!(matches!(err, Error::Config(_)), "got {err:?}");
    }
}
