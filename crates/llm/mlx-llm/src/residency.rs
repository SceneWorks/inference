//! Decoder-stack residency: hold every layer, or stream them one at a time (sc-18798).
//!
//! [`EncoderResidency::Sequential`] materializes decoder layer `i` out of a freshly opened
//! [`Weights`] view, runs it, evaluates the carry, drops the layer, and drains the view of exactly
//! the tensors that layer read — then advances. Peak weight residency over a stack pass is one
//! layer instead of all of them. [`EncoderResidency::Resident`] is the historical behaviour and
//! stays the default everywhere.
//!
//! # Why this lives here and not in the media crates
//!
//! LTX-2.5's text encoder is a Gemma 4 decoder, and on LTX the **text phase binds the peak** — the
//! encoder is 26.3 GB against a q4 DiT's ~10.6 GiB, so bounding the DiT harder cannot move it.
//! Every other consumer of this crate's decoder has the same lever available for the same reason,
//! which is why the stream is a property of [`CausalLm`](crate::CausalLm) rather than a loader inside
//! `mlx-gen-ltx`. Epic 18755 R9 names the provider-local streamed loader as the trap to avoid
//! (sc-15958); this is the shared-primitive side of that rule.
//!
//! # The two hazards, both load-bearing
//!
//! 1. **Evaluate before dropping.** MLX is lazy. Dropping a layer whose output is still an
//!    unevaluated graph frees nothing — the graph holds the weights alive — so the stream would
//!    cost a re-open per layer and bound nothing. `SequentialStack::run_layer` evaluates the
//!    carry before the layer goes out of scope. This is the same rule Z-Image's encoder stream
//!    documents on its `EncoderCarry`.
//! 2. **Drain the view.** `Array` is refcounted and the [`Weights`] map keeps its own handle on
//!    every tensor it handed out, so dropping the layer alone still leaves the map holding the
//!    bytes. [`Weights::remove_accessed`] drops exactly the keys this layer read. Measured on the
//!    DiT twin of this primitive, the distinction was 8.0 MiB vs 238.4 MiB.
//!
//! Neither hazard is visible in the output: a stream with hazard 1 or 2 unfixed returns numbers
//! identical to a correct one and merely fails to save any memory.
//!
//! 3. **Verify the GPU's view before the forward.** Every pass loads the layer into fresh Metal
//!    buffers, and under page-cache pressure the GPU can read a fresh buffer as zeros while the
//!    CPU already holds the bytes (sc-22414; see `crate::primitives::coherence`). Unlike 1 and 2
//!    this one *is* visible in the output — as deterministic garbage, not a crash — so
//!    `SequentialStack::run_layer` holds at the load boundary until the two views agree.
//!
//! # What it does not bound
//!
//! Only the **layer stack**. Token embeddings, the final norm and the LM head stay resident — on
//! Gemma 4 that is `model.embed_tokens` at ~2.01 GB against ~21.85 GB of layer projections, so
//! streaming the stack is the lever that matters. The KV cache is also untouched; an encoder
//! forward fills it for every layer, and bounding that is a separate axis (`PagedKvCache`).
//!
//! # Per-tier text-encoder quantization interacts with this
//!
//! A tier's text encoder is not always packed at the tier's width. `q4` ships the LTX-2.5 encoder
//! **dense**, on measured evidence — see
//! `mlx_gen_ltx::tiers::TEXT_ENCODER_Q4_QUALITY` for the decision, the numbers behind it and the
//! whole-pipeline-tier exception it declares. The consequence for residency, which is this
//! module's concern: on `q4` the text phase carries a *bf16* encoder, so `q4` is the tier where the
//! text phase binds hardest and where streaming buys the most — the opposite of the intuition that
//! the smallest tier has the smallest text phase. Sizes bear that out: `q4` is only about 2 %
//! smaller than `q8` overall, because the encoder it ships is the larger of the two.
//!
//! # Loader identity
//!
//! [`CausalLm::stream_observation`](crate::CausalLm::stream_observation) returns `Some` only when
//! this stack is engaged, and counts what
//! the stream actually did. That is the observation AC1 asks for: comparing outputs cannot
//! distinguish a streamed pass from a resident one — they are numerically identical by
//! construction, which is the point — so the claim "the streamed loader ran" has to be observed on
//! the loader.

use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::Array;

use crate::config::ModelConfig;
use crate::error::{Error, Result};
use crate::models::llama::{LayerPlan, LlamaLayer, MaskNarrowing, RopeTables, SharedKv};
use crate::primitives::projection::QuantSpec;
use crate::primitives::{AttnMask, KvCache, Weights};

/// Where a sequential decoder stack re-reads layers from: a single `.safetensors` file, a sharded
/// snapshot directory, or a directory paired with a pre-validated direct-shard inventory.
///
/// Unified with [`core_llm::WeightsSource`] via `From<core_llm::WeightsSource>` and
/// [`Self::to_weights_source`] (XL-2 axis 4 / AP9); [`WeightsSource`] is retained as a type alias
/// for existing `mlx-gen` callers that pass pre-validated shard inventories.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum StreamedWeightsSource {
    /// A single `.safetensors` file (`Weights::from_file`).
    File(PathBuf),
    /// A directory containing one or more `*.safetensors` shards (honoring
    /// `model.safetensors.index.json` when present to avoid opening shards past `max_layers`,
    /// restricted strictly to the directory's direct `*.safetensors` inventory).
    Dir(PathBuf),
    /// A directory paired with an explicit pre-validated direct-shard inventory (e.g. captured
    /// inside `ValidatedEncoderSource::read_unchanged`). Only shards in `shards` may ever be
    /// opened; any `model.safetensors.index.json` entry outside `shards` or using path traversal
    /// is refused before payload loading.
    ValidatedDir { dir: PathBuf, shards: Vec<PathBuf> },
}

/// Source-compatibility alias for [`StreamedWeightsSource`].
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

/// Extract the 0-based decoder layer index from a checkpoint tensor key such as
/// `model.layers.12.self_attn.q_proj.weight`, `model.language_model.layers.3.mlp.down_proj.weight`,
/// `transformer.encoder.layers.0.self_attention.dense.weight`, or StarVector-1B's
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
        || key.contains(".ple.")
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
    pub(crate) glimmer: Option<std::sync::Arc<core_llm::glimmer::source::Plan>>,
    all_shards: Vec<PathBuf>,
    indexed: Option<IndexedShardPlan>,
}

impl ShardPlan {
    /// Whether this plan was resolved from a `model.safetensors.index.json` shard index.
    pub(crate) fn is_indexed(&self) -> bool {
        self.indexed.is_some()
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

    /// Resolve the unique validated shards covering decoder layers `0..max_layers` from cache.
    pub(crate) fn shards_for_layers(&self, max_layers: usize) -> Result<Vec<PathBuf>> {
        if max_layers == 0 {
            return Ok(Vec::new());
        }
        if let Some(indexed) = &self.indexed {
            let mut shards = BTreeSet::new();
            for layer_idx in 0..max_layers {
                if let Some(msg) = indexed.missing_layer_error.get(&layer_idx) {
                    return Err(Error::Config(msg.clone()));
                }
                if let Some(layer_list) = indexed.layer_shards.get(&layer_idx) {
                    shards.extend(layer_list.iter().cloned());
                }
            }
            if !shards.is_empty() {
                return Ok(shards.into_iter().collect());
            }
        }
        Ok(self.all_shards.clone())
    }

    /// Open only the shard(s) and non-table keys needed for a single physical decoder `layer_idx`.
    pub(crate) fn open_for_layer(&self, layer_idx: usize) -> Result<Weights> {
        let shards = self.shards_for_layer(layer_idx)?;
        Weights::from_selected_with_plan(
            shards,
            |k| layer_index_of(k) == Some(layer_idx) && !core_llm::qwen4::is_table_tensor(k),
            self.glimmer.as_ref(),
        )
    }

    /// Open only the shard(s) and non-table keys needed for decoder layers `0..max_layers`.
    pub(crate) fn open_for_layers(&self, max_layers: usize) -> Result<Weights> {
        if max_layers == 0 {
            return Ok(Weights::default());
        }
        let shards = self.shards_for_layers(max_layers)?;
        Weights::from_selected_with_plan(
            &shards,
            |k| {
                layer_index_of(k).is_some_and(|idx| idx < max_layers)
                    && !core_llm::qwen4::is_table_tensor(k)
            },
            self.glimmer.as_ref(),
        )
    }

    /// Header-only probe: whether any decoder layer in `0..max_layers` carries native quantized
    /// projections (FP8, ConvRot Int8, MXFP8 via `_quantization_metadata`, `.comfy_quant`, or
    /// header dtypes) that bind natively when streamed. Keeps `native_projections` and
    /// `resident_quantization()` accurate for sequential loads whose trunk weights are BF16.
    pub(crate) fn has_native_decoder_projections(&self, max_layers: usize) -> Result<bool> {
        let shards = self.shards_for_layers(max_layers)?;
        if shards.is_empty() {
            return Ok(false);
        }
        let in_window = |k: &str| {
            layer_index_of(k).is_some_and(|idx| idx < max_layers)
                && !core_llm::qwen4::is_table_tensor(k)
        };
        let mut tables = Vec::new();
        let mut saw_candidate = false;
        for shard in &shards {
            let header = crate::load_memory::read_safetensors_header(shard)
                .map_err(|e| Error::Msg(e.to_string()))?;
            if let Some(meta) = header
                .get("__metadata__")
                .and_then(|m| m.get("_quantization_metadata"))
                .and_then(|v| v.as_str())
            {
                tables.push(meta.to_owned());
                saw_candidate = true;
            }
            if let Some(obj) = header.as_object() {
                for (key, info) in obj {
                    if !in_window(key) {
                        continue;
                    }
                    if matches!(
                        info.get("dtype").and_then(|d| d.as_str()),
                        Some("F8_E4M3" | "F8_E5M2")
                    ) || (info.get("dtype").and_then(|d| d.as_str()) == Some("I8")
                        && key.ends_with(".weight"))
                        || key.ends_with(".comfy_quant")
                    {
                        saw_candidate = true;
                    }
                }
            }
        }
        if !saw_candidate {
            return Ok(false);
        }
        let plan = mlx_layers::source::projection_plan(
            &shards,
            in_window,
            &tables,
            crate::models::qwen35::stacked_expert_key,
            crate::primitives::weights::coefficient_key,
        )?;
        Ok(plan.is_some_and(|p| {
            p.tensors.iter().any(|row| {
                in_window(&row.logical_key)
                    && row.residency.mode
                        == mlx_layers::gen_core::checkpoint_codec::ResidencyMode::Packed
            })
        }))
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
                glimmer: None,
                all_shards: vec![p.clone()],
                indexed: None,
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
            glimmer: None,
            all_shards: allowed_shards.to_vec(),
            indexed,
        })
    }

    /// Classify `path` as [`Self::Dir`] when it is a directory, else [`Self::File`].
    pub fn from_path(path: impl AsRef<Path>) -> Self {
        Self::from(core_llm::WeightsSource::from_path(path))
    }

    /// Convert to the canonical [`core_llm::WeightsSource`] (dropping any validated-shard subset
    /// metadata on `ValidatedDir`).
    pub fn to_weights_source(&self) -> core_llm::WeightsSource {
        match self {
            Self::File(path) => core_llm::WeightsSource::File(path.clone()),
            Self::Dir(dir) | Self::ValidatedDir { dir, .. } => {
                core_llm::WeightsSource::Dir(dir.clone())
            }
        }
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

    /// Open the full source as a lazy [`Weights`] view.
    pub fn open(&self) -> Result<Weights> {
        match self {
            Self::File(p) => Weights::from_file(p),
            Self::Dir(d) => Weights::from_dir(d),
            Self::ValidatedDir { shards, .. } => {
                if shards.is_empty() {
                    return Err(Error::Msg("validated shard inventory is empty".into()));
                }
                Weights::from_selected_shards(shards, |_| true)
            }
        }
    }

    /// Open only the shards/keys required for non-layer tensors (embeddings, final norm, LM head).
    /// When `self` is a sharded directory carrying `model.safetensors.index.json`, shards that hold
    /// only decoder layers are never opened.
    pub(crate) fn open_non_layer(&self) -> Result<Weights> {
        self.open_non_layer_excluding(|_| false)
    }

    /// Like [`Self::open_non_layer`], additionally omitting any tensor where `extra_skip(key)` is
    /// true (for combining `offload_policy = Sequential` vision staging with `layer_residency =
    /// Sequential` decoder layer streaming, and skipping Qwen4 lookup tables).
    pub(crate) fn open_non_layer_excluding(
        &self,
        extra_skip: impl Fn(&str) -> bool,
    ) -> Result<Weights> {
        let keep = |k: &str| {
            layer_index_of(k).is_none() && !core_llm::qwen4::is_table_tensor(k) && !extra_skip(k)
        };
        match self {
            Self::File(p) => Weights::from_selected_shards(std::slice::from_ref(p), keep),
            Self::Dir(dir) => {
                let allowed = direct_safetensors_shards(dir)?;
                let mut w = Self::open_dir_filtered_with_inventory(dir, &allowed, false, keep)?;
                w.lookup_dir = Some(dir.clone());
                Ok(w)
            }
            Self::ValidatedDir { dir, shards } => {
                let mut w = Self::open_dir_filtered_with_inventory(dir, shards, true, keep)?;
                w.lookup_dir = Some(dir.clone());
                Ok(w)
            }
        }
    }

    /// Open only the shard(s) and non-table keys needed for a single physical decoder `layer_idx`.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_for_layer(&self, layer_idx: usize) -> Result<Weights> {
        self.resolve_shard_plan()?.open_for_layer(layer_idx)
    }

    /// Open only the shards/keys needed to execute decoder layers `0..max_layers`.
    /// When `max_layers == 0`, returns an empty [`Weights`] map without touching disk.
    #[cfg_attr(not(test), allow(dead_code))]
    pub(crate) fn open_for_layers(&self, max_layers: usize) -> Result<Weights> {
        if max_layers == 0 {
            return Ok(Weights::default());
        }
        self.resolve_shard_plan()?.open_for_layers(max_layers)
    }

    fn open_dir_filtered_with_inventory(
        dir: &Path,
        allowed_shards: &[PathBuf],
        strict_inventory: bool,
        selected: impl Fn(&str) -> bool,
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
                return Weights::from_selected_shards(&shard_vec, selected);
            }
        }
        Weights::from_selected_shards(allowed_shards, selected)
    }
}

/// Where a decoder's layers live for the lifetime of the model.
///
/// Unified directly onto [`core_llm::OffloadPolicy`] (the same canonical enum as
/// `gen_core::OffloadPolicy`, SW-7020 / AP9) so no duplicate residency enum exists across `mlx-llm`
/// and `gen-core`.
pub use core_llm::OffloadPolicy as EncoderResidency;

/// What the streaming loader actually did — the canonical loader-identity record shared with
/// `core-llm` and `candle-llm` (`sc-18798`, `SW-7428`).
pub use core_llm::StreamObservation;

struct OpenShardView {
    shard: Option<PathBuf>,
    view: Weights,
    drained_layers: BTreeSet<usize>,
}

/// Single-owner per-pass weight view manager shared across every MLX sequential decoder stack
/// (`CausalLm`, `Qwen35Model`, `StarCoder2`, `GptBigCode`).
///
/// Uses a pre-resolved [`ShardPlan`] (no per-layer `read_dir` or JSON index parsing). For indexed
/// sharded directories (`model.safetensors.index.json`), opens the shard(s) carrying the current
/// physical layer and reuses an open single-shard view across adjacent layers sharing that shard
/// while still draining accessed keys per layer via [`Weights::remove_accessed`]. For single-file
/// or unindexed snapshots, opens one lazy view per pass and transparently re-opens only when a
/// looped schedule (`SenseNovaLoop`) revisits an already-drained physical layer.
pub(crate) struct PassView<'a> {
    plan: &'a ShardPlan,
    active: Option<OpenShardView>,
    max_layers: usize,
    #[cfg(test)]
    shard_opens: usize,
}

impl<'a> PassView<'a> {
    pub(crate) fn open(plan: &'a ShardPlan, max_layers: usize) -> Result<Self> {
        let mut this = Self {
            plan,
            active: None,
            max_layers,
            #[cfg(test)]
            shard_opens: 0,
        };
        if !plan.is_indexed() && max_layers > 0 {
            let view = plan.open_for_layers(max_layers)?;
            #[cfg(test)]
            {
                this.shard_opens += 1;
            }
            this.active = Some(OpenShardView {
                shard: None,
                view,
                drained_layers: BTreeSet::new(),
            });
        }
        Ok(this)
    }

    #[cfg(test)]
    pub(crate) fn shard_opens(&self) -> usize {
        self.shard_opens
    }

    /// Execute one materialized physical layer `physical` under the three load-bearing residency
    /// invariants (verify GPU view before forward, materialize boundary carry before dropping the
    /// layer, drain accessed keys + clear MLX cache on window boundaries).
    pub(crate) fn run_layer<L, R>(
        &mut self,
        physical: usize,
        observation: &StreamObservation,
        flush_window: bool,
        build: impl FnOnce(&Weights) -> Result<L>,
        forward: impl FnOnce(&L) -> Result<(R, Vec<Array>)>,
    ) -> Result<R> {
        if self.plan.is_indexed() {
            let shards = self.plan.shards_for_layer(physical)?;
            if shards.len() == 1 {
                let target_shard = &shards[0];
                let reusable = self.active.as_ref().is_some_and(|open| {
                    open.shard.as_deref() == Some(target_shard.as_path())
                        && !open.drained_layers.contains(&physical)
                });
                if !reusable {
                    // Drop the previous shard before opening the next one so only one shard's
                    // lazy map is live at a time.
                    self.active = None;
                    let max_layers = self.max_layers;
                    let view = Weights::from_selected_with_plan(
                        shards,
                        |k| {
                            layer_index_of(k).is_some_and(|idx| idx < max_layers)
                                && !core_llm::qwen4::is_table_tensor(k)
                        },
                        self.plan.glimmer.as_ref(),
                    )?;
                    #[cfg(test)]
                    {
                        self.shard_opens += 1;
                    }
                    self.active = Some(OpenShardView {
                        shard: Some(target_shard.clone()),
                        view,
                        drained_layers: BTreeSet::new(),
                    });
                }
                let open = self.active.as_mut().expect("active shard view opened");
                let out = {
                    let layer = build(&open.view)?;
                    open.view.verify_accessed_gpu_view()?;
                    observation.record_layer();
                    let (out, boundary) = forward(&layer)?;
                    if flush_window && !boundary.is_empty() {
                        MlxExecPolicy::new().materialize_all(boundary.iter())?;
                    }
                    out
                };
                open.view.remove_accessed();
                open.drained_layers.insert(physical);
                observation.record_drain();
                if flush_window {
                    mlx_rs::memory::clear_cache();
                }
                return Ok(out);
            }

            // Boundary layer spanning multiple shards: drop any cached single shard first, open
            // only this layer across its shards, drain, and release immediately.
            self.active = None;
            let mut view = self.plan.open_for_layer(physical)?;
            #[cfg(test)]
            {
                self.shard_opens += 1;
            }
            let out = {
                let layer = build(&view)?;
                view.verify_accessed_gpu_view()?;
                observation.record_layer();
                let (out, boundary) = forward(&layer)?;
                if flush_window && !boundary.is_empty() {
                    MlxExecPolicy::new().materialize_all(boundary.iter())?;
                }
                out
            };
            view.remove_accessed();
            observation.record_drain();
            drop(view);
            if flush_window {
                mlx_rs::memory::clear_cache();
            }
            return Ok(out);
        }

        let needs_reopen = self
            .active
            .as_ref()
            .is_none_or(|open| open.drained_layers.contains(&physical));
        if needs_reopen {
            self.active = None;
            let view = self.plan.open_for_layers(self.max_layers)?;
            #[cfg(test)]
            {
                self.shard_opens += 1;
            }
            self.active = Some(OpenShardView {
                shard: None,
                view,
                drained_layers: BTreeSet::new(),
            });
        }
        let open = self.active.as_mut().expect("shared view opened");
        let out = {
            let layer = build(&open.view)?;
            open.view.verify_accessed_gpu_view()?;
            observation.record_layer();
            let (out, boundary) = forward(&layer)?;
            if flush_window && !boundary.is_empty() {
                MlxExecPolicy::new().materialize_all(boundary.iter())?;
            }
            out
        };
        open.view.remove_accessed();
        open.drained_layers.insert(physical);
        observation.record_drain();
        if flush_window {
            mlx_rs::memory::clear_cache();
        }
        Ok(out)
    }
}

/// A decoder layer stack materialized in bounded windows from a re-openable source (single
/// `.safetensors` file or sharded directory).
pub(crate) struct SequentialStack {
    /// Pre-resolved shard plan cached once at load time (zero per-layer `read_dir` / JSON parse).
    shard_plan: ShardPlan,
    plan: LayerPlan,
    /// Replayed per materialized layer so a streamed layer is byte-identical to its resident twin.
    quant: Option<QuantSpec>,
    /// Maximum number of layers available to stream (respects `EncoderLoadOptions::max_layers`).
    max_layers: usize,
    /// Number of layers executed per evaluation / cache-clear window (`>= 1`).
    window_size: AtomicUsize,
    observation: Arc<StreamObservation>,
}

impl std::fmt::Debug for SequentialStack {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SequentialStack")
            .field("shard_plan", &self.shard_plan)
            .field("max_layers", &self.max_layers)
            .field("window_size", &self.window_size())
            .field(
                "layers_materialized",
                &self.observation.layers_materialized(),
            )
            .finish()
    }
}

impl SequentialStack {
    pub(crate) fn new(
        shard_plan: ShardPlan,
        plan: LayerPlan,
        quant: Option<QuantSpec>,
        max_layers: usize,
        window_size: usize,
    ) -> Self {
        Self {
            shard_plan,
            plan,
            quant,
            max_layers,
            window_size: AtomicUsize::new(window_size.max(1)),
            observation: Arc::new(StreamObservation::default()),
        }
    }

    #[cfg(test)]
    pub(crate) fn layer_plan(&self) -> &LayerPlan {
        &self.plan
    }

    #[cfg(test)]
    pub(crate) fn layer_plan_mut(&mut self) -> &mut LayerPlan {
        &mut self.plan
    }

    pub(crate) fn max_layers(&self) -> usize {
        self.max_layers
    }

    pub(crate) fn window_size(&self) -> usize {
        self.window_size.load(Ordering::Relaxed)
    }

    pub(crate) fn set_window_size(&self, window_size: usize) {
        self.window_size
            .store(window_size.max(1), Ordering::Relaxed);
    }

    pub(crate) fn set_quant(&mut self, quant: Option<QuantSpec>) {
        self.quant = quant;
    }

    pub(crate) fn observation(&self) -> &Arc<StreamObservation> {
        &self.observation
    }

    /// Open a fresh [`PassView`] for `layers_executed` layers (capped at `max_layers`).
    pub(crate) fn open_pass(&self, layers_executed: usize) -> Result<PassView<'_>> {
        self.plan.check_adapter_source()?;
        let pass = PassView::open(&self.shard_plan, layers_executed.min(self.max_layers))?;
        self.plan.check_adapter_source()?;
        Ok(pass)
    }

    /// Materialize layer `i` through `pass`, run it over `h`, drop the layer, and drain its tensors.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer_in_pass(
        &self,
        pass: &mut PassView<'_>,
        cfg: &ModelConfig,
        i: usize,
        h: &Array,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        shared: &mut SharedKv,
        flush_window: bool,
    ) -> Result<Array> {
        self.plan.check_adapter_shards(&self.shard_plan, i)?;
        pass.run_layer(
            i,
            &self.observation,
            flush_window,
            |view| self.plan.load(view, cfg, self.quant, i),
            |layer| {
                // PassView has now materialized and verified this physical layer.
                self.plan.check_adapter_shards(&self.shard_plan, i)?;
                let out = layer.forward(h, ropes, mask, narrowing, cache, i, shared)?;
                let carry = vec![out.clone()];
                Ok((out, carry))
            },
        )
    }

    /// Materialize layer `i` through `pass` once for `run`, which evaluates all that it keeps, then
    /// drop the layer and drain its tensors.
    pub(crate) fn run_tiles_in_pass(
        &self,
        pass: &mut PassView<'_>,
        cfg: &ModelConfig,
        i: usize,
        flush_window: bool,
        run: impl FnOnce(&LlamaLayer) -> Result<()>,
    ) -> Result<()> {
        self.plan.check_adapter_shards(&self.shard_plan, i)?;
        pass.run_layer(
            i,
            &self.observation,
            flush_window,
            |view| self.plan.load(view, cfg, self.quant, i),
            |layer| {
                self.plan.check_adapter_shards(&self.shard_plan, i)?;
                Ok((run(layer)?, Vec::new()))
            },
        )
    }

    /// Per-sequence batched counterpart to [`Self::run_layer_in_pass`].
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer_per_seq_in_pass(
        &self,
        pass: &mut PassView<'_>,
        cfg: &ModelConfig,
        i: usize,
        h: &Array,
        ropes: &RopeTables,
        caches: &mut [&mut dyn KvCache],
        flush_window: bool,
    ) -> Result<Array> {
        self.plan.check_adapter_shards(&self.shard_plan, i)?;
        pass.run_layer(
            i,
            &self.observation,
            flush_window,
            |view| self.plan.load(view, cfg, self.quant, i),
            |layer| {
                // PassView has now materialized and verified this physical layer.
                self.plan.check_adapter_shards(&self.shard_plan, i)?;
                let out = layer.forward_per_seq(h, ropes, caches, i)?;
                let carry = vec![out.clone()];
                Ok((out, carry))
            },
        )
    }

    /// Open a fresh lazy view of the source covering only layers `0..layers_executed` (capped at
    /// `max_layers`). Called once per stack pass.
    pub(crate) fn open_for(&self, layers_executed: usize) -> Result<Weights> {
        self.plan.check_adapter_source()?;
        let limit = layers_executed.min(self.max_layers);
        let view = self.shard_plan.open_for_layers(limit)?;
        self.plan.check_adapter_source()?;
        Ok(view)
    }

    /// Materialize layer `i` out of `view`, run it over `h`, drop the layer, and drain the view of
    /// the tensors it read. When `flush_window` is `true` (at the end of each `window_size`-layer
    /// window), forces the carry via `MlxExecPolicy::materialize` and clears MLX's allocator cache.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn run_layer_in_window(
        &self,
        view: &mut Weights,
        cfg: &ModelConfig,
        i: usize,
        h: &Array,
        ropes: &RopeTables,
        mask: AttnMask<'_>,
        narrowing: MaskNarrowing,
        cache: Option<&mut dyn KvCache>,
        shared: &mut SharedKv,
        flush_window: bool,
    ) -> Result<Array> {
        let out = {
            self.plan.check_adapter_shards(&self.shard_plan, i)?;
            let layer = self.plan.load(view, cfg, self.quant, i)?;
            // Hazard 3 (sc-22414): the layer's buffers are freshly loaded on every pass, and the
            // GPU's view of a fresh buffer can lag the CPU's. Force them resident and hold until
            // the GPU reads the same bytes before the forward consumes them.
            view.verify_accessed_gpu_view()?;
            self.plan.check_adapter_shards(&self.shard_plan, i)?;
            self.observation.record_layer();
            let out = layer.forward(h, ropes, mask, narrowing, cache, i, shared)?;
            if flush_window {
                MlxExecPolicy::new().materialize(&out)?;
            }
            out
            // `layer` drops here.
        };
        view.remove_accessed();
        self.observation.record_drain();
        if flush_window {
            mlx_rs::memory::clear_cache();
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_index_of_extracts_standard_vlm_and_chatglm_layer_keys() {
        assert_eq!(
            layer_index_of("model.layers.0.self_attn.q_proj.weight"),
            Some(0)
        );
        assert_eq!(
            layer_index_of("model.language_model.layers.49.mlp.down_proj.scales"),
            Some(49)
        );
        assert_eq!(
            layer_index_of("language_model.model.layers.47.input_layernorm.weight"),
            Some(47)
        );
        assert_eq!(
            layer_index_of("transformer.encoder.layers.27.self_attention.query_key_value.bias"),
            Some(27)
        );
        assert_eq!(
            layer_index_of("encoder.layers.5.mlp.dense_h_to_4h.weight"),
            Some(5)
        );
        assert_eq!(
            layer_index_of(
                "model.svg_transformer.transformer.model.layers.3.self_attn.q_proj.weight"
            ),
            Some(3)
        );
        assert_eq!(
            layer_index_of("model.svg_transformer.transformer.h.7.ln_1.weight"),
            Some(7)
        );
        assert_eq!(layer_index_of("mtp.layers.0.self_attn.q_proj.weight"), None);
        assert_eq!(
            layer_index_of("model.vision_tower.layers.0.attn.q_proj.weight"),
            None
        );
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
        assert_eq!(
            layer_index_of("model.visual.blocks.0.attn.qkv.weight"),
            None
        );
        assert_eq!(layer_index_of("model.embed_tokens.weight"), None);
        assert_eq!(layer_index_of("model.norm.weight"), None);
        assert_eq!(layer_index_of("lm_head.weight"), None);
        assert_eq!(layer_index_of("embedding.word_embeddings.weight"), None);
        assert_eq!(layer_index_of("encoder.final_layernorm.weight"), None);
    }

    fn write_minimal_safetensors(
        path: &Path,
        tensors: &[(&str, &str, &[usize], usize)],
        metadata: Option<serde_json::Value>,
    ) {
        let mut header = serde_json::Map::new();
        if let Some(meta) = metadata {
            header.insert("__metadata__".to_string(), meta);
        }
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
            None,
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
            .open_non_layer()
            .expect("table-only shard outside validated inventory must not block trunk load");
        assert!(trunk.contains("model.language_model.embed_tokens.weight"));
        assert!(trunk.contains("model.language_model.layers.1.ple.key_proj.weight"));
        assert!(
            !trunk.contains("model.language_model.layers.1.ple.ple_embedding.layer_multipliers")
        );

        let direct_layer1 = validated
            .open_for_layer(1)
            .expect("open_for_layer(1) must succeed with excluded table-only shard");
        assert!(direct_layer1.contains("model.language_model.layers.1.self_attn.q_proj.weight"));
        assert!(!direct_layer1
            .contains("model.language_model.layers.1.ple.ple_embedding.layer_multipliers"));

        let plan = validated
            .resolve_shard_plan()
            .expect("table-only shard outside validated inventory must not block shard plan");
        assert_eq!(
            plan.shards_for_layer(1).unwrap(),
            std::slice::from_ref(&shard_weights)
        );

        // Remove the index file after resolving the plan to prove cached plan resolution.
        std::fs::remove_file(&index_path).unwrap();
        let layer1 = plan
            .open_for_layer(1)
            .expect("cached shard plan must open layer 1 cleanly");
        assert!(layer1.contains("model.language_model.layers.1.self_attn.q_proj.weight"));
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
            .open_non_layer()
            .expect_err("path traversal on table tensor must still be refused on trunk load");
        assert!(matches!(err_trunk, Error::Config(_)), "got {err_trunk:?}");
    }

    #[test]
    fn pass_view_reuses_open_shard_across_adjacent_layers_and_drains_accessed_keys() {
        let root = tempfile::tempdir().unwrap();
        let dir = root.path().join("sharded_snapshot");
        std::fs::create_dir_all(&dir).unwrap();
        let shard1 = dir.join("model-00001-of-00002.safetensors");
        let shard2 = dir.join("model-00002-of-00002.safetensors");
        write_minimal_safetensors(
            &shard1,
            &[
                ("model.layers.0.weight", "F32", &[2, 2], 16),
                ("model.layers.1.weight", "F32", &[2, 2], 16),
            ],
            None,
        );
        write_minimal_safetensors(
            &shard2,
            &[("model.layers.2.weight", "F32", &[2, 2], 16)],
            None,
        );
        let index_path = dir.join("model.safetensors.index.json");
        std::fs::write(
            &index_path,
            serde_json::json!({
                "weight_map": {
                    "model.layers.0.weight": "model-00001-of-00002.safetensors",
                    "model.layers.1.weight": "model-00001-of-00002.safetensors",
                    "model.layers.2.weight": "model-00002-of-00002.safetensors",
                }
            })
            .to_string(),
        )
        .unwrap();

        let source = StreamedWeightsSource::Dir(dir);
        let plan = source.resolve_shard_plan().unwrap();
        // Delete index to prove PassView uses cached ShardPlan without re-reading disk index.
        std::fs::remove_file(&index_path).unwrap();

        let obs = StreamObservation::default();
        let mut pass = PassView::open(&plan, 3).unwrap();
        assert_eq!(pass.shard_opens(), 0);

        // Layer 0 opens shard1 (open #1).
        pass.run_layer(
            0,
            &obs,
            false,
            |view| {
                assert!(view.contains("model.layers.0.weight"));
                assert!(view.contains("model.layers.1.weight"));
                let _ = view.require("model.layers.0.weight")?;
                Ok(())
            },
            |_| Ok(((), Vec::new())),
        )
        .unwrap();
        assert_eq!(pass.shard_opens(), 1);

        // Adjacent layer 1 shares shard1: reuses the open shard without re-opening, and layer 0's
        // key was already drained via `remove_accessed()`.
        pass.run_layer(
            1,
            &obs,
            true,
            |view| {
                assert!(
                    !view.contains("model.layers.0.weight"),
                    "layer 0 must be drained before layer 1 runs"
                );
                let _ = view.require("model.layers.1.weight")?;
                Ok(())
            },
            |_| Ok(((), Vec::new())),
        )
        .unwrap();
        assert_eq!(pass.shard_opens(), 1);

        // Layer 2 lives in shard2: switches shard (open #2).
        pass.run_layer(
            2,
            &obs,
            true,
            |view| {
                let _ = view.require("model.layers.2.weight")?;
                Ok(())
            },
            |_| Ok(((), Vec::new())),
        )
        .unwrap();
        assert_eq!(pass.shard_opens(), 2);

        // Looped revisit of layer 0 transparently re-opens shard1 (open #3).
        pass.run_layer(
            0,
            &obs,
            true,
            |view| {
                let _ = view.require("model.layers.0.weight")?;
                Ok(())
            },
            |_| Ok(((), Vec::new())),
        )
        .unwrap();
        assert_eq!(pass.shard_opens(), 3);
        assert_eq!(obs.layers_materialized(), 4);
        assert_eq!(obs.view_drains(), 4);
    }

    #[test]
    fn shard_plan_detects_native_decoder_projections_when_trunk_is_bf16() {
        let root = tempfile::tempdir().unwrap();
        let dense_file = root.path().join("dense.safetensors");
        write_minimal_safetensors(
            &dense_file,
            &[
                ("model.embed_tokens.weight", "BF16", &[4, 4], 32),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "BF16",
                    &[4, 4],
                    32,
                ),
            ],
            None,
        );
        let dense_plan = StreamedWeightsSource::File(dense_file)
            .resolve_shard_plan()
            .unwrap();
        assert!(!dense_plan.has_native_decoder_projections(1).unwrap());

        let fp8_file = root.path().join("fp8.safetensors");
        let qmeta = serde_json::json!({
            "format_version": "1.0",
            "layers": {
                "model.layers.0.self_attn.q_proj": {
                    "format": "float8_e4m3fn"
                }
            }
        })
        .to_string();
        write_minimal_safetensors(
            &fp8_file,
            &[
                ("model.embed_tokens.weight", "BF16", &[4, 4], 32),
                (
                    "model.layers.0.self_attn.q_proj.weight",
                    "F8_E4M3",
                    &[4, 4],
                    16,
                ),
                (
                    "model.layers.0.self_attn.q_proj.weight_scale",
                    "F32",
                    &[],
                    4,
                ),
            ],
            Some(serde_json::json!({ "_quantization_metadata": qmeta })),
        );
        let fp8_plan = StreamedWeightsSource::File(fp8_file)
            .resolve_shard_plan()
            .unwrap();
        assert_eq!(
            fp8_plan.has_native_decoder_projections(1).unwrap(),
            mlx_layers::source::metal_available()
        );
        // Zero loaded layers inspects no decoder layers.
        assert!(!fp8_plan.has_native_decoder_projections(0).unwrap());
    }

    #[test]
    fn weights_source_classifies_file_and_dir_and_empty_layers_is_noop() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            WeightsSource::from_path(dir.path()),
            WeightsSource::Dir(dir.path().to_path_buf())
        );
        let file = dir.path().join("model.safetensors");
        assert_eq!(
            WeightsSource::from_path(&file),
            WeightsSource::File(file.clone())
        );
        // Zero executed layers opens no shards even on an empty directory.
        let w = WeightsSource::Dir(dir.path().to_path_buf())
            .open_for_layers(0)
            .unwrap();
        assert!(w.is_empty());
    }

    #[test]
    fn streamed_index_refuses_path_traversal_absolute_and_unvalidated_shards_before_load() {
        let root = tempfile::tempdir().unwrap();
        let enc_dir = root.path().join("text_encoder");
        let other_dir = root.path().join("other");
        std::fs::create_dir_all(&enc_dir).unwrap();
        std::fs::create_dir_all(&other_dir).unwrap();
        // Deliberately write non-safetensors garbage into both the validated shard and the
        // attacker target so any payload read would fail with a safetensors parse error rather
        // than our pre-load index refusal (`Error::Config`).
        let valid_shard = enc_dir.join("model.safetensors");
        let extra_shard = enc_dir.join("extra.safetensors");
        let other_shard = other_dir.join("model.safetensors");
        std::fs::write(&valid_shard, b"not-a-safetensors-file").unwrap();
        std::fs::write(&extra_shard, b"not-a-safetensors-file").unwrap();
        std::fs::write(&other_shard, b"not-a-safetensors-file").unwrap();

        let validated = WeightsSource::validated_dir(&enc_dir, vec![valid_shard.clone()]);
        let unvalidated = WeightsSource::Dir(enc_dir.clone());
        let index_path = enc_dir.join("model.safetensors.index.json");

        // 1. Relative traversal (`../other/model.safetensors`) refused before payload load.
        let cases = [
            "../other/model.safetensors".to_string(),
            other_shard.display().to_string(),
            "sub/model.safetensors".to_string(),
            "model.bin".to_string(),
        ];
        for bad_target in &cases {
            let index = serde_json::json!({
                "weight_map": {
                    "model.embed_tokens.weight": "model.safetensors",
                    "model.layers.0.self_attn.q_proj.weight": bad_target,
                }
            });
            std::fs::write(&index_path, index.to_string()).unwrap();
            for source in [&validated, &unvalidated] {
                let err = source
                    .open_for_layers(1)
                    .expect_err("malicious index path must be refused");
                assert!(
                    matches!(err, Error::Config(_)),
                    "expected pre-load Error::Config for `{bad_target}`, got {err:?}"
                );
                let err_non_layer = source
                    .open_non_layer()
                    .expect_err("malicious index path must be refused even on non-layer open");
                assert!(
                    matches!(err_non_layer, Error::Config(_)),
                    "expected pre-load Error::Config for `{bad_target}`, got {err_non_layer:?}"
                );
            }
        }

        // 2. A direct sibling shard outside `ValidatedDir`'s sealed inventory is refused.
        let extra_index = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "extra.safetensors",
            }
        });
        std::fs::write(&index_path, extra_index.to_string()).unwrap();
        let err = validated
            .open_for_layers(1)
            .expect_err("shard outside validated inventory must be refused");
        assert!(
            matches!(err, Error::Config(_)),
            "expected pre-load Error::Config for unvalidated sibling shard, got {err:?}"
        );
        let err_non_layer = validated
            .open_non_layer()
            .expect_err("strict validated inventory refuses unvalidated sibling in index");
        assert!(
            matches!(err_non_layer, Error::Config(_)),
            "expected pre-load Error::Config for unvalidated sibling shard, got {err_non_layer:?}"
        );
    }
}
