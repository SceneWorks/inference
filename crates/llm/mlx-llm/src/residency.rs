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
use crate::models::llama::{LayerPlan, MaskNarrowing, RopeTables, SharedKv};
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
/// or `transformer.encoder.layers.0.self_attention.dense.weight`. Returns `None` for non-layer keys
/// (`embed_tokens`, `norm`, `lm_head`, vision towers, etc.).
pub(crate) fn layer_index_of(key: &str) -> Option<usize> {
    let rest = key
        .split_once(".layers.")
        .map(|(_, r)| r)
        .or_else(|| key.strip_prefix("layers."))?;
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

impl StreamedWeightsSource {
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
        match self {
            Self::File(p) => Weights::from_file(p),
            Self::Dir(dir) => {
                let allowed = direct_safetensors_shards(dir)?;
                Self::open_dir_filtered_with_inventory(dir, &allowed, false, |k| {
                    layer_index_of(k).is_none()
                })
            }
            Self::ValidatedDir { dir, shards } => {
                Self::open_dir_filtered_with_inventory(dir, shards, true, |k| {
                    layer_index_of(k).is_none()
                })
            }
        }
    }

    /// Open only the shards/keys needed to execute decoder layers `0..max_layers`.
    /// When `max_layers == 0`, returns an empty [`Weights`] map without touching disk.
    pub(crate) fn open_for_layers(&self, max_layers: usize) -> Result<Weights> {
        if max_layers == 0 {
            return Ok(Weights::default());
        }
        match self {
            Self::File(p) => Weights::from_file(p),
            Self::Dir(dir) => {
                let allowed = direct_safetensors_shards(dir)?;
                Self::open_dir_filtered_with_inventory(dir, &allowed, false, |k| {
                    layer_index_of(k).is_some_and(|idx| idx < max_layers)
                })
            }
            Self::ValidatedDir { dir, shards } => {
                Self::open_dir_filtered_with_inventory(dir, shards, true, |k| {
                    layer_index_of(k).is_some_and(|idx| idx < max_layers)
                })
            }
        }
    }

    fn open_dir_filtered_with_inventory(
        dir: &Path,
        allowed_shards: &[PathBuf],
        strict_inventory: bool,
        selected: impl Fn(&str) -> bool,
    ) -> Result<Weights> {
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
                } else if strict_inventory && resolved.is_none() {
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

/// What the streaming loader actually did — the loader-identity record.
///
/// Counters are cumulative across forwards and shared with every clone of the `Arc`, so a caller
/// can snapshot before a pass and diff after. A resident model has no `StreamObservation` at all
/// ([`CausalLm::stream_observation`] returns `None`), which is a stronger statement than a counter
/// reading zero: it says the streaming loader was never constructed, not that it ran and did
/// nothing.
///
/// [`CausalLm::stream_observation`]: crate::CausalLm::stream_observation
#[derive(Debug, Default)]
pub struct StreamObservation {
    layers_materialized: AtomicUsize,
    view_drains: AtomicUsize,
    passes: AtomicUsize,
    layers_per_pass: AtomicUsize,
}

impl StreamObservation {
    /// Layers built out of a reopened view and then dropped, over every forward so far.
    pub fn layers_materialized(&self) -> usize {
        self.layers_materialized.load(Ordering::Relaxed)
    }

    /// [`Weights::remove_accessed`] calls — one per materialized layer when the stream is correct.
    /// A drain count below the materialization count means layers were built without releasing the
    /// view's handle on their tensors, i.e. the stream is bounding nothing.
    pub fn view_drains(&self) -> usize {
        self.view_drains.load(Ordering::Relaxed)
    }

    /// Completed stack passes.
    pub fn passes(&self) -> usize {
        self.passes.load(Ordering::Relaxed)
    }

    /// Layers the most recent completed pass covered.
    ///
    /// The discriminator for a stream that ran but covered an empty range: `passes()` advances,
    /// `layers_materialized()` does not, and this reads 0.
    pub fn layers_in_last_pass(&self) -> usize {
        self.layers_per_pass.load(Ordering::Relaxed)
    }

    pub(crate) fn record_layer(&self) {
        self.layers_materialized.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_drain(&self) {
        self.view_drains.fetch_add(1, Ordering::Relaxed);
    }

    pub(crate) fn record_pass(&self, layers: usize) {
        self.passes.fetch_add(1, Ordering::Relaxed);
        self.layers_per_pass.store(layers, Ordering::Relaxed);
    }
}

/// A decoder layer stack materialized in bounded windows from a re-openable source (single
/// `.safetensors` file or sharded directory).
pub(crate) struct SequentialStack {
    /// The single file or sharded directory layers are re-read from. Must stay readable for the
    /// model's lifetime — the stream reopens only the shards needed per pass.
    source: WeightsSource,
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
            .field("source", &self.source)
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
        source: WeightsSource,
        plan: LayerPlan,
        quant: Option<QuantSpec>,
        max_layers: usize,
        window_size: usize,
    ) -> Self {
        Self {
            source,
            plan,
            quant,
            max_layers,
            window_size: AtomicUsize::new(window_size.max(1)),
            observation: Arc::new(StreamObservation::default()),
        }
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

    /// Open a fresh lazy view of the source covering only layers `0..layers_executed` (capped at
    /// `max_layers`). Called once per stack pass.
    pub(crate) fn open_for(&self, layers_executed: usize) -> Result<Weights> {
        let limit = layers_executed.min(self.max_layers);
        self.source.open_for_layers(limit)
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
            let layer = self.plan.load(view, cfg, self.quant, i)?;
            // Hazard 3 (sc-22414): the layer's buffers are freshly loaded on every pass, and the
            // GPU's view of a fresh buffer can lag the CPU's. Force them resident and hold until
            // the GPU reads the same bytes before the forward consumes them.
            view.verify_accessed_gpu_view()?;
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
        assert_eq!(layer_index_of("model.embed_tokens.weight"), None);
        assert_eq!(layer_index_of("model.norm.weight"), None);
        assert_eq!(layer_index_of("lm_head.weight"), None);
        assert_eq!(layer_index_of("embedding.word_embeddings.weight"), None);
        assert_eq!(layer_index_of("encoder.final_layernorm.weight"), None);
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
