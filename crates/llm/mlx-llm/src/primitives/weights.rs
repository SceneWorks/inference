//! Safetensors weight loading.
//!
//! [`Weights`] is a flat name → `Array` map loaded from a single file or a sharded HF snapshot
//! directory (`model-00001-of-0000N.safetensors`, …). Models look tensors up by their HF key via
//! [`Weights::require`] / [`Weights::get`]. MLX reads safetensors on the CPU stream by default; the
//! arrays are lifted to the GPU lazily on first use.
//!
//! # The access set, and why a lazy map needs one
//!
//! Every successful [`Weights::require`] / [`Weights::get`] records its key. That set is what lets a
//! *streaming* loader ([`crate::residency`]) release a decoder layer's weights the moment the layer
//! has run: `Array` is refcounted, so dropping the built layer frees nothing while this map still
//! holds its own handle on the same buffers. [`Weights::remove_accessed`] drops exactly the handles
//! the last layer read — not a prefix sweep, so a key the layer *should* have read and did not is
//! left behind as a discriminator rather than deleted along with the rest.
//!
//! This mirrors `mlx_gen::weights::Weights`, whose block-window loaders established the primitive
//! (sc-15750). The two crates cannot share a type — `mlx-gen` depends on `mlx-llm`, not the reverse
//! — so the semantics are mirrored deliberately and the names kept identical.

use std::cell::{Cell, RefCell};
use std::collections::{HashMap, HashSet};
use std::path::Path;

use core_llm::CancelFlag;
use mlx_rs::Array;

use crate::error::{Error, Result};

type NamedPeftFactors = HashMap<String, (Array, Array, f32)>;

#[derive(Debug)]
struct PeftBindings {
    named: NamedPeftFactors,
    bound: RefCell<HashSet<String>>,
}

/// A loaded set of named weight tensors.
#[derive(Debug, Default)]
pub struct Weights {
    tensors: HashMap<String, Array>,
    native_bindings: Cell<u64>,
    pub(crate) glimmer_lora: Option<Box<super::glimmer_lora::Factors>>,
    glimmer_int4: Option<core_llm::glimmer::int4::Plan>,
    pub(crate) glimmer_plan: Option<std::sync::Arc<core_llm::glimmer::source::Plan>>,
    source_reads: mlx_layers::source::SourceReads,
    peft: Option<Box<PeftBindings>>,
    /// Keys read through [`Weights::require`] / [`Weights::get`] since the last
    /// [`Weights::remove_accessed`]. See the module docs.
    accessed: RefCell<HashSet<String>>,
    /// Keys whose handle [`Weights::materialize_groups`] dropped once the model's own arrays had
    /// consumed them (sc-24446). Still [`contained`](Weights::contains) — layout probes keep
    /// answering — but no longer readable.
    released: HashSet<String>,
    /// The snapshot directory a Qwen4 lookup table is read from. The table is far larger than
    /// memory, so none of its tensors is in `tensors`.
    pub(crate) lookup_dir: Option<std::path::PathBuf>,
}

/// What [`Weights::materialize_groups`] did, for the load's tests and probes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Materialized {
    /// Output groups evaluated (empty groups are skipped).
    pub groups: usize,
    /// Source tensors read, verified and released group by group.
    pub released: usize,
    /// Accessed sources no output group consumed: read, verified and kept, exactly as
    /// [`Weights::verify_accessed_gpu_view`] would have. A complete model enumeration leaves none.
    pub leftover: usize,
    /// The most MLX's buffer cache held right after any group's `clear_cache` (zero: every
    /// consumed buffer left MLX's cache before the next group read its sources).
    pub cache_after_groups: usize,
    /// Time spent waiting for the Metal driver to return released buffers (pacing).
    pub paced: std::time::Duration,
}

/// Footprint headroom the pacing allows beyond what the model has built and the previous group
/// released: host-heap and driver noise.
pub const MATERIALIZE_PACE_SLACK_BYTES: u64 = 128 * 1024 * 1024;

/// The process's `phys_footprint` (macOS `rusage_info_v4`), for pacing a materialization against
/// the Metal driver's asynchronous buffer release.
pub(crate) mod footprint {
    use std::time::{Duration, Instant};

    extern "C" {
        fn proc_pid_rusage(pid: i32, flavor: i32, buffer: *mut u64) -> i32;
    }

    /// The current footprint, or `0` if the kernel will not say (pacing then never waits).
    pub(crate) fn current() -> u64 {
        let mut info = [0u64; 64];
        // SAFETY: `info` outlives the call and is larger than `rusage_info_v4`.
        let rc = unsafe { proc_pid_rusage(std::process::id() as i32, 4, info.as_mut_ptr()) };
        if rc == 0 {
            info[9]
        } else {
            0
        }
    }

    #[cfg(test)]
    thread_local! {
        /// How often this thread waited.
        pub(crate) static WAITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    }

    /// Wait (bounded) until `read` reports at most `limit`; how long it waited.
    pub(crate) fn wait_until_at_most(read: &mut dyn FnMut() -> u64, limit: u64) -> Duration {
        #[cfg(test)]
        WAITS.set(WAITS.get() + 1);
        let start = Instant::now();
        while read() > limit && start.elapsed() < MAX_WAIT {
            std::thread::sleep(Duration::from_millis(2));
        }
        start.elapsed()
    }

    /// The longest one wait: the driver's release was measured at ≤ 1.25 s.
    const MAX_WAIT: Duration = Duration::from_secs(3);
}

/// Current Darwin process physical footprint, including host and Metal allocations.
/// Returns zero if the host cannot provide the measurement.
pub fn process_footprint_bytes() -> u64 {
    footprint::current()
}

/// The StarVector adapter applies LayerNorm over [image tokens, hidden channels].
/// Its matrix-shaped weight is an elementwise coefficient in both loaders and admission.
pub(crate) fn coefficient_key(key: &str) -> bool {
    key == "model.image_projection.norm.weight"
}

impl Weights {
    /// Construct directly from an in-memory map (used by converters and tests).
    pub fn from_map(tensors: HashMap<String, Array>) -> Self {
        Self {
            tensors,
            native_bindings: Cell::new(0),
            glimmer_int4: None,
            glimmer_plan: None,
            glimmer_lora: None,
            source_reads: Default::default(),
            peft: None,
            accessed: RefCell::new(HashSet::new()),
            released: HashSet::new(),
            lookup_dir: None,
        }
    }

    pub fn from_observed_map(
        tensors: HashMap<String, Array>,
        source_reads: mlx_layers::source::SourceReads,
    ) -> Self {
        Self {
            source_reads,
            ..Self::from_map(tensors)
        }
    }

    /// Bind only the validated publisher matrices. Use the original,
    /// uncast publisher tensors. Reads name the individual operands.
    pub fn with_glimmer_int4(mut self, plan: core_llm::glimmer::int4::Plan) -> Self {
        self.glimmer_int4 = Some(plan);
        self
    }

    /// Read the exact contracted A and B pair. Routed Qwen expert banks pack
    /// one rank per expert on the shared inner axis.
    pub(crate) fn peft_pair<P>(
        &self,
        item: &core_llm::adapter::ResolvedLoraProjection<P>,
        suffix: &str,
        experts: i32,
    ) -> Result<(&Array, &Array)> {
        use mlx_rs::Dtype;
        let rank = i32::try_from(item.rank)
            .map_err(|_| Error::Config("LoRA rank overflows i32".into()))?;
        let in_features = i32::try_from(item.in_features)
            .map_err(|_| Error::Config("LoRA in_features overflows i32".into()))?;
        let out_features = i32::try_from(item.out_features)
            .map_err(|_| Error::Config("LoRA out_features overflows i32".into()))?;
        let expected_dtype = match item.dtype {
            core_llm::adapter::SafetensorsDType::F32 => Dtype::Float32,
            core_llm::adapter::SafetensorsDType::BF16 => Dtype::Bfloat16,
            core_llm::adapter::SafetensorsDType::F16 => Dtype::Float16,
        };
        let lora_a = self.require(&item.lora_a_key)?;
        let lora_b = self.require(&item.lora_b_key)?;
        if lora_a.dtype() != expected_dtype || lora_b.dtype() != expected_dtype {
            return Err(Error::Config(format!(
                "adapter tensor dtype mismatch on layer {} `{}`: expected {:?}, got A={:?} B={:?}",
                item.layer,
                suffix,
                expected_dtype,
                lora_a.dtype(),
                lora_b.dtype()
            )));
        }
        let packed_rank = rank
            .checked_mul(experts)
            .ok_or_else(|| Error::Config("packed LoRA rank overflow".into()))?;
        if lora_a.shape() != [packed_rank, in_features]
            || lora_b.shape() != [out_features, packed_rank]
        {
            return Err(Error::Config(format!(
                "adapter tensor shapes disagree with contract on layer {} `{}`: A={:?} B={:?}",
                item.layer,
                suffix,
                lora_a.shape(),
                lora_b.shape()
            )));
        }
        Ok((lora_a, lora_b))
    }

    fn check_adapter_source(&self) -> Result<()> {
        if let Some(factors) = &self.glimmer_lora {
            factors.ensure_unchanged()?;
        }
        Ok(())
    }

    pub(crate) fn has_peft_bindings(&self) -> bool {
        self.peft.is_some()
    }

    /// Scope PEFT residuals to the models built from this private weight view.
    /// Keys are the exact base projection weight keys used by model constructors.
    pub fn with_peft_lora(mut self, factors: NamedPeftFactors) -> Self {
        self.peft = Some(Box::new(PeftBindings {
            named: factors,
            bound: RefCell::new(HashSet::new()),
        }));
        self
    }

    /// Refuse a checkpoint if any declared adapter target went unused at construction.
    pub fn verify_peft_lora_bound(&self) -> Result<()> {
        if let Some(peft) = &self.peft {
            let bound = peft.bound.borrow();
            if let Some(key) = peft.named.keys().filter(|key| !bound.contains(*key)).min() {
                return Err(Error::Config(format!("PEFT adapter did not bind {key}")));
            }
        }
        Ok(())
    }

    pub(crate) fn native_bindings(&self) -> u64 {
        self.native_bindings.get()
    }

    pub(crate) fn native_load_report(&self) -> core_llm::LoadReport {
        core_llm::LoadReport {
            projections: self.source_reads.native_projection_report(),
            ..Default::default()
        }
    }

    /// Load every tensor from a single `.safetensors` file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
        let path = path.as_ref();
        crate::load_progress::register_files(&[path.to_path_buf()]);
        let (mut tensors, metadata) = crate::load_progress::load_with_metadata(path)
            .map_err(|e| Error::Msg(format!("load_safetensors {}: {e}", path.display())))?;
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "mlx-llm::primitives::Weights::from_file",
            crate::model_input_proof::InputRole::ModelWeights,
            &[path],
        );
        let declarations: Vec<_> = metadata
            .get("_quantization_metadata")
            .cloned()
            .into_iter()
            .collect();
        let source_reads = mlx_layers::source::prepare_sources_for_consumers(
            &mut tensors,
            &[path.to_owned()],
            &declarations,
            crate::models::qwen35::stacked_expert_key,
            coefficient_key,
            |_, _| mlx_rs::Dtype::Bfloat16,
        )?;
        Ok(Self {
            source_reads,
            ..Self::from_map(tensors)
        })
    }

    /// List all `*.safetensors` shards in `dir` in sorted order.
    pub(crate) fn dir_shards(dir: &Path) -> Result<Vec<std::path::PathBuf>> {
        let mut shards: Vec<_> = std::fs::read_dir(dir)?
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

    /// Load and merge every `*.safetensors` shard in a snapshot directory.
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self> {
        Self::from_shards(Self::dir_shards(dir.as_ref())?)
    }

    /// [`Self::from_dir`] omitting tensors where `skip(name)` is true.
    pub(crate) fn from_dir_without(
        dir: impl AsRef<Path>,
        skip: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        let shards = Self::dir_shards(dir.as_ref())?;
        Self::from_selected_shards(&shards, |name| !skip(name))
    }

    pub(crate) fn from_shards(shards: Vec<std::path::PathBuf>) -> Result<Self> {
        Self::from_selected_shards(&shards, |_| true)
    }

    /// Load a Qwen4 snapshot without its lookup table, which
    /// [`NgramTable`](core_llm::qwen4::NgramTable) reads row by row instead. Files that hold nothing
    /// else are not opened.
    pub(crate) fn from_lookup_dir(dir: &Path) -> Result<Self> {
        Self::from_lookup_dir_without(dir, |_| false)
    }

    /// [`Self::from_lookup_dir`] additionally omitting tensors where `skip(name)` is true.
    pub(crate) fn from_lookup_dir_without(dir: &Path, skip: impl Fn(&str) -> bool) -> Result<Self> {
        let shards = core_llm::qwen4::weight_shards(dir).map_err(|e| Error::Msg(e.to_string()))?;
        let weights = Self::from_selected_shards(&shards, |key| {
            !core_llm::qwen4::is_table_tensor(key) && !skip(key)
        })?;
        Ok(Self {
            lookup_dir: Some(dir.to_path_buf()),
            ..weights
        })
    }

    /// The snapshot directory of a Qwen4 model's lookup table.
    pub(crate) fn lookup_dir(&self) -> Option<&Path> {
        self.lookup_dir.as_deref()
    }

    /// Cooperative-cancel counterpart to [`Self::from_file`].
    pub fn from_file_with_cancel(
        path: impl AsRef<Path>,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        let _guard = core_llm::install_load_cancel(cancel.cloned());
        Self::from_file(path)
    }

    /// Cooperative-cancel counterpart to [`Self::from_dir`].
    pub fn from_dir_with_cancel(
        dir: impl AsRef<Path>,
        cancel: Option<&core_llm::CancelFlag>,
    ) -> Result<Self> {
        let _guard = core_llm::install_load_cancel(cancel.cloned());
        Self::from_dir(dir)
    }

    /// Open the caller's validated shards in order and bind only its component. The selector
    /// includes companion keys, so a media tower can skip a neighboring vision tower or
    /// deferred decoder layers before allocating their decoded operands.
    pub fn from_selected_shards(
        shards: &[std::path::PathBuf],
        selected: impl Fn(&str) -> bool,
    ) -> Result<Self> {
        Self::from_selected_with_plan(shards, selected, None)
    }

    pub(crate) fn from_selected_with_plan(
        shards: &[std::path::PathBuf],
        selected: impl Fn(&str) -> bool,
        glimmer: Option<&std::sync::Arc<core_llm::glimmer::source::Plan>>,
    ) -> Result<Self> {
        core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
        if let Some(plan) = glimmer {
            super::glimmer_lora::check_shards(plan.base().seals(), shards)?;
        }
        crate::load_progress::register_files(shards);
        let mut tensors = HashMap::new();
        let mut declarations = Vec::new();
        for shard in shards {
            core_llm::check_load_canceled().map_err(|_| Error::Canceled)?;
            let (part, meta) = crate::load_progress::load_with_metadata(shard)
                .map_err(|e| Error::Msg(format!("load_safetensors {}: {e}", shard.display())))?;
            declarations.extend(meta.get("_quantization_metadata").cloned());
            for (name, tensor) in part {
                if !selected(&name) {
                    continue;
                }
                if tensors.insert(name.clone(), tensor).is_some() {
                    return Err(Error::Msg(format!(
                        "duplicate key {name} in {}",
                        shard.display()
                    )));
                }
            }
        }
        #[cfg(feature = "model-inference-proof")]
        crate::model_input_proof::record_reader_paths(
            "mlx-llm::primitives::Weights::from_dir",
            crate::model_input_proof::InputRole::ModelWeights,
            shards,
        );
        // The sealed plan owns all native planes, including signed I8
        // vision matrices which are not generic ConvRot coefficients.
        if let Some(plan) = glimmer {
            super::glimmer_lora::check_shards(plan.base().seals(), shards)?;
            return Ok(Self {
                glimmer_plan: Some(plan.clone()),
                ..Self::from_map(tensors)
            });
        }
        let source_reads = mlx_layers::source::prepare_sources_for_consumers(
            &mut tensors,
            shards,
            &declarations,
            crate::models::qwen35::stacked_expert_key,
            coefficient_key,
            |_, _| mlx_rs::Dtype::Bfloat16,
        )?;
        Ok(Self {
            source_reads,
            ..Self::from_map(tensors)
        })
    }

    /// Inspect its header without marking a tensor for materialization.
    pub(crate) fn metadata(&self, key: &str) -> Option<&Array> {
        self.tensors.get(key)
    }

    /// Fetch a tensor by key, erroring if absent. Records the key in the access set.
    pub fn require(&self, key: &str) -> Result<&Array> {
        if self.released.contains(key) {
            return Err(released(key));
        }
        let value = self
            .tensors
            .get(key)
            .ok_or_else(|| Error::MissingTensor(key.to_string()))?;
        self.accessed.borrow_mut().insert(key.to_owned());
        Ok(value)
    }

    /// Fetch a tensor by key if present. Records the key in the access set. A released key reads
    /// as absent: its bytes now live only in the model that consumed them.
    pub fn get(&self, key: &str) -> Option<&Array> {
        let value = self.tensors.get(key)?;
        self.accessed.borrow_mut().insert(key.to_owned());
        Some(value)
    }

    /// Whether a key is present (a released key still is: the checkpoint carries it).
    pub fn contains(&self, key: &str) -> bool {
        self.tensors.contains_key(key) || self.released.contains(key)
    }

    /// A held tensor's shape, **without** recording an access — a layout probe like
    /// [`Weights::contains`], for checking a checkpoint before a group-by-group load
    /// ([`Weights::materialize_groups`]) whose final verification covers every accessed key.
    pub fn shape(&self, key: &str) -> Option<Vec<i32>> {
        self.tensors.get(key).map(|a| a.shape().to_vec())
    }

    /// Number of loaded tensors, released ones included.
    pub fn len(&self) -> usize {
        self.tensors.len() + self.released.len()
    }

    /// Whether no tensors are loaded.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// All loaded tensor keys, released ones included.
    pub fn keys(&self) -> impl Iterator<Item = &str> {
        self.tensors
            .keys()
            .chain(self.released.iter())
            .map(|s| s.as_str())
    }

    /// Evaluate only the tensors read since the last [`Weights::remove_accessed`].
    ///
    /// A streaming loader calls this **before** draining, so the layer it just built has consumed
    /// its source bytes while the map still holds them — without evaluating the rest of the
    /// checkpoint, which would defeat the bounded residency the stream exists for.
    ///
    /// This is also the [`mlx_rs::transforms::eval`] that makes the subsequent drop a real release:
    /// MLX is lazy, so an unevaluated graph over a dropped tensor keeps the buffer alive anyway.
    pub fn materialize_accessed(&self) -> Result<()> {
        self.check_adapter_source()?;
        let accessed = self.accessed.borrow();
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new()
                .materialize_all(accessed.iter().filter_map(|key| self.tensors.get(key)))?;
        }
        for key in accessed.iter() {
            if let Some(array) = self.tensors.get(key) {
                self.source_reads.materialized(key, array)?;
            }
        }
        self.check_adapter_source()
    }

    /// Materialize the tensors read since the last [`Weights::remove_accessed`] in bounded batches
    /// and verify that the GPU reads each one as the bytes the CPU holds (sc-22414).
    ///
    /// This is the load boundary every model constructor and the streaming loader cross before a
    /// graph consumes the bytes: a lazy `Load` is forced here, on its own (CPU) stream, in batches
    /// of at most [`Weights::VERIFY_BATCH_BYTES`] so a cold multi-gigabyte file never becomes one
    /// submission, and each batch is then checked through
    /// [`coherence::verify_gpu_view`](crate::primitives::coherence::verify_gpu_view). Keys are
    /// visited in sorted order so the batching is deterministic.
    ///
    /// Only the *accessed* set is touched, for the same reason [`Weights::materialize_accessed`]
    /// restricts itself: evaluating the rest of a checkpoint would defeat bounded residency.
    pub fn verify_accessed_gpu_view(&self) -> Result<()> {
        self.verify_accessed_gpu_view_with_cancel(None)
    }

    pub(crate) fn verify_accessed_gpu_view_with_cancel(
        &self,
        cancel: Option<&CancelFlag>,
    ) -> Result<()> {
        check_cancel(cancel)?;
        self.check_adapter_source()?;
        let accessed = self.accessed.borrow();
        let mut keys: Vec<&str> = accessed.iter().map(String::as_str).collect();
        keys.sort_unstable();
        let mut batch: Vec<(&str, &Array)> = Vec::new();
        let mut bytes = 0usize;
        for key in keys {
            let Some(array) = self.tensors.get(key) else {
                continue;
            };
            bytes = bytes.saturating_add(array.nbytes());
            batch.push((key, array));
            if bytes >= Self::VERIFY_BATCH_BYTES {
                Self::verify_batch(&batch, cancel)?;
                batch.clear();
                bytes = 0;
            }
        }
        if !batch.is_empty() {
            Self::verify_batch(&batch, cancel)?;
        }
        for key in accessed.iter() {
            check_cancel(cancel)?;
            if let Some(array) = self.tensors.get(key) {
                self.source_reads.materialized(key, array)?;
            }
        }
        self.check_adapter_source()?;
        check_cancel(cancel)
    }

    /// Upper bound on the bytes one [`Weights::verify_accessed_gpu_view`] batch evaluates at once.
    pub const VERIFY_BATCH_BYTES: usize = 512 * 1024 * 1024;

    fn verify_batch(batch: &[(&str, &Array)], cancel: Option<&CancelFlag>) -> Result<()> {
        check_cancel(cancel)?;
        {
            use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
            mlx_layers::exec_policy::MlxExecPolicy::new()
                .materialize_all(batch.iter().map(|(_, a)| *a))?;
        }
        check_cancel(cancel)?;
        crate::primitives::coherence::verify_gpu_view(batch.iter().copied())?;
        check_cancel(cancel)
    }

    /// Materialize a freshly built model **group by group**, releasing each group's consumed
    /// sources as it goes (sc-24446) — the load order MLX load admission prices.
    ///
    /// `groups` are the model's own arrays (dense weights, casts, quantized triples, stacked
    /// expert banks, norm results) in build order, one group per decoder layer plus the arrays
    /// outside the layer stack ([`crate::models::CausalLm::param_groups`],
    /// [`crate::models::Qwen35Model::param_groups`]). For each group:
    ///
    /// 1. its pending safetensors `Load`s are read on the CPU stream
    ///    ([`mlx_rs::transforms::eval_pending_loads`]) — so no GPU op below ever waits on the disk
    ///    (sc-24245);
    /// 2. every source that read made resident is checked for a coherent GPU view
    ///    ([`coherence::verify_gpu_view`](crate::primitives::coherence::verify_gpu_view), sc-22414);
    /// 3. the group is evaluated (quantize, cast, split, stack — all GPU work over resident
    ///    inputs);
    /// 4. this map's handles on those sources are dropped and MLX's buffer cache is cleared, so a
    ///    source consumed into a different array (a quantized projection, a BF16 cast, a stacked
    ///    bank) is returned to the system before the next group reads its own.
    ///
    /// Peak resident memory is therefore the arrays already built plus **one group's** sources and
    /// conversions — never the whole payload beside the whole derived set, which is what verifying
    /// every source up front and deriving lazily on the first request held.
    ///
    /// **Pacing.** The Metal driver returns a released buffer to the system asynchronously
    /// (measured 0.1–1.25 s after `clear_cache`), so a fast load could read group after group
    /// while earlier groups' sources still count against the process. Before each group reads,
    /// the process's `phys_footprint` is held (waiting, at most 3 s) to what it had at the start
    /// plus the arrays built so far, the previous group's released sources (those consumed into
    /// different arrays — a source the model keeps as stored shares its buffer and is not
    /// released) and [`MATERIALIZE_PACE_SLACK_BYTES`] — so at most one released group is
    /// outstanding.
    ///
    /// Every accessed source is still evaluated and verified before this returns, so the load
    /// boundary guarantee of [`Weights::verify_accessed_gpu_view`] holds: a source no group consumed
    /// (an enumeration gap) is read, verified and kept, and counted in
    /// [`Materialized::leftover`]. Sources that were already resident when this was called (an
    /// in-memory map) are verified and kept. Released keys stay [`contained`](Weights::contains).
    pub fn materialize_groups(&mut self, groups: &[Vec<Array>]) -> Result<Materialized> {
        self.check_adapter_source()?;
        let report = self.materialize_groups_paced(groups, &mut footprint::current)?;
        self.check_adapter_source()?;
        Ok(report)
    }

    /// [`Weights::materialize_groups`] with the footprint reader injectable — the seam the pacing
    /// test drives a slow driver release through.
    fn materialize_groups_paced(
        &mut self,
        groups: &[Vec<Array>],
        read_footprint: &mut dyn FnMut() -> u64,
    ) -> Result<Materialized> {
        let mut accessed: Vec<String> = self.accessed.borrow().iter().cloned().collect();
        accessed.sort_unstable();
        let (resident, mut pending): (Vec<String>, Vec<String>) = accessed
            .into_iter()
            .filter(|key| self.tensors.contains_key(key))
            .partition(|key| is_available(&self.tensors[key]));
        crate::primitives::coherence::verify_gpu_view(
            resident
                .iter()
                .map(|key| (key.as_str(), &self.tensors[key])),
        )?;
        for key in &resident {
            self.source_reads.materialized(key, &self.tensors[key])?;
        }
        let mut report = Materialized::default();
        // Pacing (see the method docs): what the footprint may hold before the next group reads.
        let start = read_footprint();
        let mut built = 0u64;
        let mut released_last = 0u64;
        for group in groups.iter().filter(|g| !g.is_empty()) {
            let waited = footprint::wait_until_at_most(
                read_footprint,
                start
                    .saturating_add(built)
                    .saturating_add(released_last)
                    .saturating_add(MATERIALIZE_PACE_SLACK_BYTES),
            );
            report.paced = report.paced.saturating_add(waited);
            {
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                mlx_layers::exec_policy::MlxExecPolicy::new()
                    .materialize_pending_loads(group.iter())?;
            }
            let (read, rest): (Vec<String>, Vec<String>) = pending
                .into_iter()
                .partition(|key| is_available(&self.tensors[key]));
            pending = rest;
            crate::primitives::coherence::verify_gpu_view(
                read.iter().map(|key| (key.as_str(), &self.tensors[key])),
            )?;
            {
                use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
                mlx_layers::exec_policy::MlxExecPolicy::new().materialize_all(group.iter())?;
            }
            built = group
                .iter()
                .fold(built, |b, a| b.saturating_add(a.nbytes() as u64));
            // What the driver now owes back: the sources consumed into different arrays. A
            // source the model keeps as one of its own arrays (a BF16 matrix used as stored)
            // shares its buffer and is not released.
            let kept: HashSet<usize> = group.iter().map(data_address).collect();
            released_last = read
                .iter()
                .map(|key| &self.tensors[key])
                .filter(|a| !kept.contains(&data_address(a)))
                .map(|a| a.nbytes() as u64)
                .sum();
            for key in read {
                self.source_reads.materialized(&key, &self.tensors[&key])?;
                self.tensors.remove(&key);
                self.released.insert(key);
                report.released += 1;
            }
            mlx_rs::memory::clear_cache();
            report.cache_after_groups = report
                .cache_after_groups
                .max(mlx_rs::memory::get_cache_memory());
            report.groups += 1;
        }
        report.leftover = pending.len();
        let mut batch: Vec<(&str, &Array)> = Vec::new();
        let mut bytes = 0usize;
        for key in &pending {
            let array = &self.tensors[key];
            bytes = bytes.saturating_add(array.nbytes());
            batch.push((key, array));
            if bytes >= Self::VERIFY_BATCH_BYTES {
                Self::verify_batch(&batch, None)?;
                batch.clear();
                bytes = 0;
            }
        }
        if !batch.is_empty() {
            Self::verify_batch(&batch, None)?;
        }
        for key in &pending {
            self.source_reads.materialized(key, &self.tensors[key])?;
        }
        Ok(report)
    }

    /// Drop every tensor read through [`Weights::require`] / [`Weights::get`] since the previous
    /// call, and reset the access set.
    ///
    /// LOAD-BEARING, not decorative: `Array` is refcounted, so dropping a built decoder layer frees
    /// nothing while this map still holds its own handle on the same buffers. Draining *exactly the
    /// accessed keys* — rather than sweeping a `model.layers.{i}.` prefix — is what leaves a key the
    /// layer should have read but did not behind as an observable discriminator
    /// ([`Weights::unused_keys`]) instead of deleting it along with the rest.
    pub fn remove_accessed(&mut self) {
        let accessed = std::mem::take(self.accessed.get_mut());
        for key in accessed {
            self.tensors.remove(&key);
        }
    }

    /// Forget every tensor whose key starts with `prefix`, so that the load reads none of them.
    pub(crate) fn remove_prefix(&mut self, prefix: &str) {
        self.tensors.retain(|key, _| !key.starts_with(prefix));
    }

    /// Every stored key **not** yet read — the complement of the access set. A loader-conformance
    /// test constructs a model against a candidate map and asserts this is empty, proving no tensor
    /// was silently ignored.
    pub fn unused_keys(&self) -> Vec<&str> {
        let accessed = self.accessed.borrow();
        self.tensors
            .keys()
            .map(String::as_str)
            .filter(|k| !accessed.contains(*k))
            .collect()
    }

    /// Consume into the underlying `name → Array` map (used by the snapshot writer, which drains the
    /// loaded tensor set into its safetensors output).
    pub fn into_map(self) -> HashMap<String, Array> {
        self.tensors
    }
}

/// The error a read of a [released](Weights::materialize_groups) key returns.
fn released(key: &str) -> Error {
    Error::Msg(format!(
        "tensor `{key}` was released once the model's load materialized it; read it before \
         materializing, or from a fresh `Weights`"
    ))
}

/// The address of `a`'s data (evaluated): equal for two handles on one buffer.
pub fn data_address(a: &Array) -> usize {
    // SAFETY: `a` is a live, evaluated array; the accessor only reads its data pointer (MLX's
    // `array::data<T>` reinterprets the pointer whatever the dtype).
    unsafe { mlx_sys::mlx_array_data_uint8(a.as_ptr()) as usize }
}

/// Whether `a` holds its data (evaluated, or built from host memory) — MLX's `is_available`,
/// which mlx-rs does not expose.
pub(crate) fn is_available(a: &Array) -> bool {
    let mut available = false;
    // SAFETY: `a.as_ptr()` is a live `mlx_array` for the duration of the call, and the out
    // pointer is a valid `bool`.
    let status = unsafe { mlx_sys::_mlx_array_is_available(&mut available, a.as_ptr()) };
    status == 0 && available
}

/// Evaluate a model's own arrays group by group, clearing MLX's buffer cache after each, once its
/// constructor has verified every source ([`Weights::verify_accessed_gpu_view`]). The
/// non-releasing twin of [`Weights::materialize_groups`] for a caller-owned map: every derived
/// array (quantized projection, cast, split, stacked bank) exists before the constructor returns,
/// so a forward never builds one — and never reads a source — inside its command stream
/// (sc-24446, sc-24245).
pub(crate) fn eval_groups(groups: &[Vec<Array>]) -> Result<()> {
    eval_groups_with_cancel(groups, None)
}

pub(crate) fn eval_groups_with_cancel(
    groups: &[Vec<Array>],
    cancel: Option<&CancelFlag>,
) -> Result<()> {
    use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
    check_cancel(cancel)?;
    let policy = mlx_layers::exec_policy::MlxExecPolicy::new();
    for group in groups.iter().filter(|g| !g.is_empty()) {
        policy.materialize_all(group.iter())?;
        mlx_rs::memory::clear_cache();
        check_cancel(cancel)?;
    }
    Ok(())
}

pub(crate) fn check_cancel(cancel: Option<&CancelFlag>) -> Result<()> {
    if let Some(cancel) = cancel {
        cancel.check_or(|| Error::Canceled)?;
    }
    Ok(())
}

impl mlx_layers::MlxWeightSource for Weights {
    fn glimmer_int4_matrix(&self, base: &str) -> Option<core_llm::glimmer::int4::Matrix> {
        if let Some(plan) = &self.glimmer_plan {
            return match plan.weights() {
                core_llm::glimmer::source::Weights::Int4(p) => p.matrix(base),
                _ => None,
            };
        }
        self.glimmer_int4.as_ref()?.matrix(base)
    }

    fn peft_lora(&self, key: &str) -> Option<(&Array, &Array, f32)> {
        let peft = self.peft.as_ref()?;
        let (a, b, scale) = peft.named.get(key)?;
        peft.bound.borrow_mut().insert(key.to_owned());
        Some((a, b, *scale))
    }

    fn native_bound(&self) {
        self.native_bindings.set(self.native_bindings.get() + 1);
    }
    fn peek(&self, key: &str) -> Option<&Array> {
        self.metadata(key)
    }
    fn observation(&self, key: &str) -> Option<mlx_layers::source::Observation> {
        self.source_reads.get(key)
    }
    fn get(&self, key: &str) -> Option<&Array> {
        self.get(key)
    }
    fn convrot_rotation(&self, group: usize, build: impl FnOnce() -> Array) -> Array {
        self.source_reads.rotation(group, build)
    }
}

/// Bind only a matrix named in the exact plan. Streamed views use the
/// same access tracker and full plan as their resident counterparts.
pub(crate) fn glimmer_projection(
    plan: &core_llm::glimmer::source::Plan,
    w: &(impl mlx_layers::MlxWeightSource + ?Sized),
    key: &str,
) -> Result<mlx_layers::Projection> {
    use core_llm::glimmer::source::Weights as Format;
    use mlx_layers::{glimmer_q8, NativeProjection, Projection};
    let base = key.strip_suffix(".weight").unwrap_or(key);
    let invalid = || Error::Config(format!("missing native Glimmer projection {key}"));
    match plan.weights() {
        Format::Q8(p) => {
            if p.base().variant() != core_llm::adapter::glimmer::Variant::MlxQ8 {
                return Err(invalid());
            }
            if let Some(target) = core_llm::glimmer::q8::mlx_retained_projection(base) {
                let (n, k) = target.shape();
                let weight = w.require(&format!("{base}.weight"))?;
                if p.matrix(base).is_some()
                    || weight.dtype() != mlx_rs::Dtype::Bfloat16
                    || weight.shape() != [n as i32, k as i32]
                    || ["scales", "biases", "bias"]
                        .iter()
                        .any(|suffix| w.peek(&format!("{base}.{suffix}")).is_some())
                {
                    return Err(invalid());
                }
                return Ok(Projection::Dense {
                    weight: weight.clone(),
                    bias: None,
                });
            }
            let matrix = p.matrix(base).ok_or_else(invalid)?;
            match glimmer_q8::load(matrix, w)? {
                glimmer_q8::Weight::Projection(proj) => Ok(proj),
                _ => Err(invalid()),
            }
        }
        Format::Int4(p) => {
            let matrix = p.matrix(base).ok_or_else(invalid)?;
            match Projection::native(w, key, matrix.biased())? {
                Some(proj @ Projection::Native(NativeProjection::GlimmerInt4(_))) => Ok(proj),
                _ => Err(invalid()),
            }
        }
        _ => Err(invalid()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fixture::{assert_fixture_is_self_removing, Fixture};

    #[test]
    fn caller_owned_load_checks_cancel_without_native_work() {
        let cancel = CancelFlag::new();
        cancel.cancel();
        let weights = Weights::default();
        assert!(matches!(
            weights.verify_accessed_gpu_view_with_cancel(Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            eval_groups_with_cancel(&[], Some(&cancel)),
            Err(Error::Canceled)
        ));
    }

    #[test]
    fn require_and_get_on_in_memory_map() {
        let mut m = HashMap::new();
        m.insert(
            "a.weight".to_string(),
            Array::from_slice(&[1.0f32, 2.0], &[2]),
        );
        let w = Weights::from_map(m);
        assert_eq!(w.len(), 1);
        assert!(w.contains("a.weight"));
        assert!(w.require("a.weight").is_ok());
        assert!(w.get("missing").is_none());
        assert!(matches!(w.require("missing"), Err(Error::MissingTensor(_))));
    }

    #[test]
    fn save_then_load_roundtrip() {
        // sc-17768: a guarded fixture root, so the tree leaves on `Drop` even when an assertion
        // below panics. It also has to outlive every `Weights` read here — MLX's
        // `load_safetensors` is lazy, so the tensors are still bound to this directory.
        let dir = Fixture::new("mlx-llm-weights-test-", None);
        let path = dir.join("model.safetensors");
        let a = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[2, 2]);
        Array::save_safetensors([("w", &a)], None, &path).unwrap();

        let w = Weights::from_file(&path).unwrap();
        assert_eq!(w.require("w").unwrap().shape(), &[2, 2]);

        let w2 = Weights::from_dir(&dir).unwrap();
        assert!(w2.contains("w"));
    }

    /// Drop-regression for this suite's fixture helper: the root leaves with the value. Flip
    /// [`Fixture::new`]'s builder to `disable_cleanup(true)` and this goes RED.
    #[test]
    fn weights_fixture_is_self_removing() {
        assert_fixture_is_self_removing(Fixture::new("mlx-llm-weights-test-", None));
    }

    /// `layers` f32 `[rows, 1024]` "layers" (consumed into a half-size BF16 cast) and one BF16
    /// matrix of the same element count kept as stored, saved to a file and lazily reopened.
    fn materialize_fixture(dir: &Fixture, layers: usize, rows: i32) -> Weights {
        let path = dir.join("model.safetensors");
        let layer = |i: usize| {
            let data: Vec<f32> = (0..rows as usize * 1024)
                .map(|j| ((i * 7 + j) % 97) as f32 * 0.01)
                .collect();
            Array::from_slice(&data, &[rows, 1024])
        };
        let mut tensors: Vec<(String, Array)> =
            (0..layers).map(|i| (format!("l{i}.w"), layer(i))).collect();
        tensors.push((
            "keep".into(),
            layer(99).as_dtype(mlx_rs::Dtype::Bfloat16).unwrap(),
        ));
        Array::save_safetensors(tensors.iter().map(|(k, v)| (k.as_str(), v)), None, &path).unwrap();
        Weights::from_file(&path).unwrap()
    }

    fn cast_groups(w: &Weights, layers: usize) -> Vec<Vec<Array>> {
        let mut groups: Vec<Vec<Array>> = (0..layers)
            .map(|i| {
                vec![w
                    .require(&format!("l{i}.w"))
                    .unwrap()
                    .as_dtype(mlx_rs::Dtype::Bfloat16)
                    .unwrap()]
            })
            .collect();
        groups.push(vec![w.require("keep").unwrap().clone()]);
        groups
    }

    /// sc-24446: [`Weights::materialize_groups`] reads, verifies, converts and **releases** one
    /// group at a time — measured as what macOS charges the process, its exact `phys_footprint`
    /// peak — so it holds the arrays already built plus one group's sources and the previous
    /// group's not-yet-returned ones, never every source beside every conversion; MLX's cache is
    /// empty after every group, and nothing stays lazy.
    ///
    /// Eight 64 MiB F32 layers cast to BF16: holding every source beside every cast would be
    /// 512 + 256 + 32 MiB; the paced order peaks under the 288 MiB built, two layers' sources and
    /// the pacing slack.
    ///
    /// MUTATION: keep the map's handle (`self.tensors.remove(&key)` skipped) or skip the
    /// `clear_cache`, and this goes RED. (Pacing is pinned deterministically by
    /// `a_group_waits_for_the_driver_to_return_the_previous_groups_sources`: on an idle machine
    /// the driver happens to release fast enough here that its absence moves this peak by only
    /// ~30 MiB.)
    #[test]
    fn materialize_groups_releases_each_groups_consumed_sources() {
        use crate::test_fixture::footprint;
        const MIB: u64 = 1024 * 1024;
        let dir = Fixture::new("mlx-llm-materialize-", None);
        let mut w = materialize_fixture(&dir, 8, 16 * 1024);
        let groups = cast_groups(&w, 8);
        mlx_rs::memory::clear_cache();
        footprint::settle();
        let base = footprint::current();
        footprint::reset_peak();
        let report = w.materialize_groups(&groups).unwrap();
        let peak = footprint::peak_since_reset().saturating_sub(base);
        assert_eq!((report.groups, report.released, report.leftover), (9, 9, 0));
        assert_eq!(
            report.cache_after_groups, 0,
            "MLX's cache kept a consumed buffer"
        );
        assert!(
            groups.iter().flatten().all(is_available),
            "a lazy array left"
        );
        let built = 8 * 32 * MIB + 32 * MIB;
        eprintln!(
            "materialize: footprint peak {} MiB, paced {:?}",
            peak / MIB,
            report.paced
        );
        assert!(
            peak <= built + 2 * 64 * MIB + MATERIALIZE_PACE_SLACK_BYTES,
            "footprint peak {} MiB: more than one group's sources beside the built arrays \
             (paced {:?})",
            peak / MIB,
            report.paced
        );
        // A released key is still in the checkpoint, but no longer readable.
        assert!(w.contains("l0.w") && w.keys().any(|k| k == "l0.w"));
        assert!(w.require("l0.w").is_err());
        assert!(w.get("l0.w").is_none());
    }

    /// The pacing (see [`Weights::materialize_groups`]): with a driver that has not yet returned
    /// the previous group's sources — a footprint that stays high for 40 reads — the next group
    /// waits until it drops, and only then reads.
    ///
    /// MUTATION: make `wait_until_at_most` return at once and this goes RED.
    #[test]
    fn a_group_waits_for_the_driver_to_return_the_previous_groups_sources() {
        let dir = Fixture::new("mlx-llm-materialize-", None);
        let mut w = materialize_fixture(&dir, 2, 256);
        let groups = cast_groups(&w, 2);
        let reads = std::cell::Cell::new(0u32);
        // The first read is the start; the first group's pacing check passes; then the driver
        // "holds" 1 TiB for 40 reads before releasing.
        let mut fake = || {
            reads.set(reads.get() + 1);
            if (3..43).contains(&reads.get()) {
                1 << 40
            } else {
                1 << 30
            }
        };
        let report = w.materialize_groups_paced(&groups, &mut fake).unwrap();
        assert_eq!(report.groups, 3);
        // Clock-free: the second group polled the footprint until the driver released (read 43),
        // and only then read its sources.
        assert!(
            reads.get() >= 44,
            "the second group read while the first group's sources were outstanding ({} reads)",
            reads.get()
        );
    }

    /// A source no group consumed is still read and verified before the load returns (the
    /// sc-24245 load boundary), kept in the map, and counted as a leftover.
    #[test]
    fn a_source_no_group_consumes_is_read_verified_and_kept() {
        let dir = Fixture::new("mlx-llm-materialize-", None);
        let mut w = materialize_fixture(&dir, 4, 256);
        let consumed = w
            .require("l0.w")
            .unwrap()
            .as_dtype(mlx_rs::Dtype::Bfloat16)
            .unwrap();
        let orphan = w.require("l1.w").unwrap().clone();
        assert!(!is_available(&orphan));
        let report = w.materialize_groups(&[vec![consumed]]).unwrap();
        assert_eq!((report.released, report.leftover), (1, 1));
        assert!(is_available(w.require("l1.w").unwrap()));
        assert!(is_available(&orphan));
    }

    /// The view-drain primitive the sequential decoder stack is built on (sc-18798).
    ///
    /// Two properties, and the second is the one that makes it worth having over a prefix sweep:
    ///
    /// 1. `remove_accessed` drops exactly what was read since the last drain, and resets the set —
    ///    so draining after layer 0 must not touch layer 1's tensors.
    /// 2. A key under the drained prefix that was **not** read survives, and `unused_keys` names it.
    ///    `remove_prefix("model.layers.0.")` would delete it along with the rest, turning an omitted
    ///    constructor read into silence.
    ///
    /// MUTATION: make `remove_accessed` sweep by prefix instead of by access set, and the
    /// `never_read` assertion goes RED. Make `require`/`get` stop recording, and the first
    /// `len()` assertion goes RED.
    #[test]
    fn remove_accessed_drains_exactly_what_was_read() {
        let t = |v: f32| Array::from_slice(&[v], &[1]);
        let mut m = HashMap::new();
        m.insert("model.layers.0.q".to_string(), t(0.0));
        m.insert("model.layers.0.k".to_string(), t(1.0));
        m.insert("model.layers.0.never_read".to_string(), t(2.0));
        m.insert("model.layers.1.q".to_string(), t(3.0));
        let mut w = Weights::from_map(m);
        assert_eq!(w.unused_keys().len(), 4, "nothing has been read yet");

        // "Build layer 0" — read its q and k, but not `never_read`.
        w.require("model.layers.0.q").expect("q");
        w.get("model.layers.0.k").expect("k");
        w.remove_accessed();

        assert_eq!(w.len(), 2, "exactly the two read tensors were dropped");
        assert!(
            w.contains("model.layers.0.never_read"),
            "a key under the same prefix that the layer did NOT read must survive the drain — a \
             prefix sweep would delete it and hide the omitted read"
        );
        assert!(
            w.contains("model.layers.1.q"),
            "the next layer's tensors must be untouched"
        );

        // The access set reset with the drain: reading layer 1 and draining again must not
        // retroactively remove anything else.
        w.require("model.layers.1.q").expect("layer 1 q");
        w.remove_accessed();
        assert_eq!(w.keys().collect::<Vec<_>>(), ["model.layers.0.never_read"]);
        assert_eq!(w.unused_keys(), ["model.layers.0.never_read"]);
    }

    #[test]
    fn xl2_lifecycle_cancel_load_activity_source_pins_and_residency_identity() {
        // Axis 4: EncoderResidency IS core_llm::OffloadPolicy (== gen_core::OffloadPolicy).
        assert_eq!(
            std::any::TypeId::of::<crate::residency::EncoderResidency>(),
            std::any::TypeId::of::<core_llm::OffloadPolicy>()
        );
        assert_eq!(
            std::any::TypeId::of::<crate::residency::EncoderResidency>(),
            std::any::TypeId::of::<mlx_layers::gen_core::OffloadPolicy>()
        );
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("model.safetensors");
        let header = br#"{"w":{"dtype":"F32","shape":[2,2],"data_offsets":[0,16]}}"#;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(&(header.len() as u64).to_le_bytes());
        bytes.extend_from_slice(header);
        for v in [1.0f32, 2.0, 3.0, 4.0] {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        std::fs::write(&path, &bytes).unwrap();
        let file_len = bytes.len() as u64;

        let shared_ws = core_llm::WeightsSource::File(path.clone());
        let streamed_ws = crate::residency::StreamedWeightsSource::from(&shared_ws);
        assert_eq!(streamed_ws.to_weights_source(), shared_ws);

        // Axis 3: LoadActivity emitted on single-file load with component total registered.
        let events = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
        let sink = events.clone();
        let _observer = load_progress::LoadActivityObserver::new(move |ev| {
            sink.lock().unwrap().push(ev);
        });
        let w = Weights::from_file(&path).unwrap();
        let arr = w.require("w").unwrap();
        mlx_rs::transforms::eval([arr]).unwrap();
        let recorded = events.lock().unwrap();
        assert!(
            recorded.iter().flatten().any(|a| {
                a.phase == load_progress::LoadActivityPhase::Loading
                    && a.bytes_read > 0
                    && a.component_total_bytes == Some(file_len)
            }),
            "expected Loading activity with component_total_bytes={file_len}, got {recorded:?}"
        );
        drop(recorded);

        // Axis 1: Cooperative load cancellation aborts before reading weights.
        let cancel = core_llm::CancelFlag::new();
        cancel.cancel();
        assert!(matches!(
            Weights::from_file_with_cancel(&path, Some(&cancel)),
            Err(Error::Canceled)
        ));
        assert!(matches!(
            Weights::from_dir_with_cancel(dir.path(), Some(&cancel)),
            Err(Error::Canceled)
        ));
        let cancelled_spec =
            core_llm::LoadSpec::from_weights_source(shared_ws.clone()).with_cancel(cancel);
        assert!(matches!(
            crate::LlamaProvider::load(&cancelled_spec),
            Err(core_llm::Error::Canceled)
        ));

        // Axis 5: Tampered source seal refused by LlamaProvider::load before reading weights.
        let seal = core_llm::SourceSeal::pin(&path).unwrap();
        std::fs::write(&path, b"tampered-safetensors-payload").unwrap();
        let tampered_spec =
            core_llm::LoadSpec::from_weights_source(shared_ws).with_source_seal(seal);
        assert!(matches!(
            crate::LlamaProvider::load(&tampered_spec),
            Err(core_llm::Error::Unsupported(_))
        ));
    }
}
