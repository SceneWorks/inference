//! The step-seam cache every softmax-attention decoder shares (epic sc-24128, story sc-24138).
//!
//! [`StepKvCache`] is the [`DecodeCache`] the llama family ([`CausalLm`]), StarCoder2 and the
//! StarVector-1B GPTBigCode decoder hand the step seam. It is one type with three backings, so no
//! decoder keeps a private cache of its own (E0):
//!
//! * **static** — one preallocated [`StaticKvCache`] per layer, sized once for the request's bound
//!   ([`StepKvCache::preallocated`]): written in place, rolled back by moving the offset, buffer
//!   addresses stable for the cache's life. The fast path's default (story sc-24132's template,
//!   generalized to per-layer shapes: Gemma 4's layer types disagree on head count and width, and
//!   DeepSeek-V2's materialized MLA caches keys and values of different widths).
//! * **growing** — the [`ContiguousKvCache`] concat, the reference oracle's arithmetic kept
//!   selectable through the seam (E2) and the backing the multimodal providers decode on.
//! * **paged** — a [`PagedKvCache`] over a shared block pool. Kept behind the seam rather than
//!   replaced: it is what the continuous-batching / prefix-sharing paths are built on (ragged
//!   batches over one pool, copy-on-write prefix blocks), which a per-request preallocation cannot
//!   express.
//!
//! The cache also carries the RoPE **position delta** (M-RoPE's `mrope_delta`): a decoder adds it
//! to [`DecodeCache::len`] to position the tokens a step feeds after a multimodal prefill.
//!
//! [`CausalLm`]: crate::models::CausalLm

mod glimmer_packed;
#[cfg(test)]
pub(crate) use glimmer_packed::tests::fixture as glimmer_int4_fixture;
#[cfg(all(test, feature = "cuda"))]
pub(crate) use glimmer_packed::tests::nvfp4_config as glimmer_nvfp4_config;
pub use glimmer_packed::GlimmerPackedKv;
pub(crate) use glimmer_packed::PROMPT_KV_TILE;

use candle_core::{DType, Device, Tensor};

use crate::error::{Error, Result};
use crate::primitives::decode_cache::{tensor_bytes, CacheMemory, DecodeCache};
use crate::primitives::device_positions::DevicePositions;
use crate::primitives::kv_cache::{
    ContiguousKvCache, IndexedKv, KvCache, KvCacheKind, Retention, StaticKvCache, StoredKv,
};
use crate::primitives::lasting::LastingMemory;
use crate::primitives::paged_kv_cache::PagedKvCache;
use std::sync::Arc;

/// One layer's cached key/value geometry.
#[derive(Clone, Debug)]
pub struct LayerKvShape {
    /// Causal window (including this token) and largest provisional block.
    /// None keeps the entire history.
    pub retention: Option<(usize, usize)>,
    /// Cached K/V heads (the un-expanded GQA count; the full head count for MLA).
    pub kv_heads: usize,
    /// Key head width.
    pub key_dim: usize,
    /// Value head width (differs from `key_dim` only for MLA).
    pub value_dim: usize,
    /// The device the layer (and so its cache) lives on — per layer for a pipeline-sharded model.
    pub device: Device,
}

impl LayerKvShape {
    fn rows(&self, capacity: usize) -> usize {
        self.retention
            .map_or(capacity, |r| Retention::new(r).capacity().min(capacity))
    }
}

/// A decoder's per-layer KV geometry: what a preallocation allocates and what admission prices.
/// `None` marks a layer that caches nothing (a Gemma 4 `num_kv_shared_layers` tail layer, which
/// attends its donor's keys).
#[derive(Clone, Debug)]
pub struct KvLayout {
    /// One entry per decoder layer.
    pub layers: Vec<Option<LayerKvShape>>,
    /// The cached tensors' dtype (the decoder's compute dtype).
    pub dtype: DType,
}

impl KvLayout {
    /// K + V bytes one sequence position costs across every caching layer.
    pub fn bytes_per_position(&self) -> usize {
        self.layers.iter().flatten().fold(0usize, |acc, l| {
            acc.saturating_add(
                l.kv_heads
                    .saturating_mul(l.key_dim.saturating_add(l.value_dim))
                    .saturating_mul(self.dtype.size_in_bytes()),
            )
        })
    }

    /// Bytes [`StepKvCache::preallocated`] allocates for `capacity` positions (batch 1). Saturating.
    pub fn static_bytes(&self, capacity: usize) -> usize {
        self.layers.iter().flatten().fold(0usize, |acc, l| {
            acc.saturating_add(StaticKvCache::buffer_bytes_with_value_dim(
                1,
                1,
                l.kv_heads,
                l.key_dim,
                l.value_dim,
                l.rows(capacity),
                self.dtype,
            ))
        })
    }

    /// The `(kv_heads, max(key_dim, value_dim))` of the layer whose K/V are widest per position —
    /// the largest `kv_heads × max(key_dim, value_dim)` — the scalar pair an admission geometry
    /// carries so `layers × kv_heads × head_dim × 2` covers every layer, whatever its type.
    ///
    /// The pair is taken from **one** layer rather than maxing the head count and the head width
    /// independently: Gemma 4's sliding layers are many narrow heads and its full layers few wide
    /// ones (e.g. 8×256 vs `k_eq_v` 1×512), and the independent maxima (8×512) would price twice
    /// what any layer holds. `(0, 0)` when no layer caches anything.
    pub fn widest_layer(&self) -> (usize, usize) {
        self.layers
            .iter()
            .flatten()
            .map(|l| (l.kv_heads, l.key_dim.max(l.value_dim)))
            .fold((0, 0), |widest, layer| {
                if layer.0.saturating_mul(layer.1) > widest.0.saturating_mul(widest.1) {
                    layer
                } else {
                    widest
                }
            })
    }
}

enum Backing {
    Growing(ContiguousKvCache),
    Static(Vec<Option<StaticKvCache>>),
    Paged(PagedKvCache),
}

/// The shared step-seam cache (see the module docs).
pub struct StepKvCache {
    backing: Backing,
    glimmer_packed: Option<glimmer_packed::Format>,
    rope_delta: i32,
    bytes_per_position: usize,
    /// The device-staged step positions of a static backing built
    /// [`with_device_positions`](Self::with_device_positions) (sc-24441); `None` otherwise.
    positions: Option<DevicePositions>,
    /// Where the snapshots of a [`Self::snapshot_room`] go.
    lasting: Option<Arc<dyn LastingMemory>>,
}

impl std::fmt::Debug for StepKvCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let backing = match &self.backing {
            Backing::Growing(_) => "growing",
            Backing::Static(_) => "static",
            Backing::Paged(_) => "paged",
        };
        f.debug_struct("StepKvCache")
            .field("backing", &backing)
            .field("len", &KvCache::offset(self))
            .field("rope_delta", &self.rope_delta)
            .field("device_positions", &self.positions.is_some())
            .finish()
    }
}

impl StepKvCache {
    /// An empty cache on the growing ([`ContiguousKvCache`]) backing.
    pub fn growing(layout: &KvLayout) -> Self {
        Self {
            glimmer_packed: None,
            backing: Backing::Growing(ContiguousKvCache::with_layout(layout)),
            rope_delta: 0,
            bytes_per_position: layout.bytes_per_position(),
            positions: None,
            lasting: None,
        }
    }

    /// An empty cache whose caching layers are each one preallocated [`StaticKvCache`] of
    /// `capacity` positions on the layer's own device — [`KvLayout::static_bytes`] of memory,
    /// allocated here, once. `capacity == 0` is [`Error::Msg`].
    pub fn preallocated(layout: &KvLayout, capacity: usize) -> Result<Self> {
        Self::preallocated_batched(layout, 1, capacity)
    }

    /// [`Self::preallocated`] for `batch` uniform sequences sharing one preallocated static cache
    /// (`batch >= 1`, `capacity >= 1`).
    pub fn preallocated_batched(layout: &KvLayout, batch: usize, capacity: usize) -> Result<Self> {
        Self::allocate(layout, batch, capacity, None)
    }

    fn allocate(
        layout: &KvLayout,
        batch: usize,
        capacity: usize,
        glimmer_packed: Option<core_llm::glimmer::Config>,
    ) -> Result<Self> {
        if batch == 0 || capacity == 0 {
            return Err(Error::Msg(
                "a static KV cache needs positive batch size and capacity".into(),
            ));
        }
        let layers = layout
            .layers
            .iter()
            .map(|l| {
                l.as_ref()
                    .map(|l| {
                        let (keys, values) = match (glimmer_packed, l.retention) {
                            (Some(cfg), None) => glimmer_packed::storage(cfg.tier())?,
                            _ => ((l.key_dim, layout.dtype), (l.value_dim, layout.dtype)),
                        };
                        StaticKvCache::with_storage(
                            1,
                            batch,
                            l.kv_heads,
                            keys,
                            values,
                            l.rows(capacity),
                            &l.device,
                        )
                        .map(|cache| cache.retained(capacity, l.retention.map(Retention::new)))
                    })
                    .transpose()
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            glimmer_packed: glimmer_packed.map(|cfg| glimmer_packed::Format::new(cfg, layout)),
            backing: Backing::Static(layers),
            rope_delta: 0,
            bytes_per_position: layout.bytes_per_position().saturating_mul(batch),
            positions: None,
            lasting: None,
        })
    }

    /// An empty cache of one sequence that writes batch row `row` of this static cache in
    /// place, `pad` positions in. It is the cache of a request decoding alone: its positions
    /// count from the first token, and it returns no padding.
    pub(crate) fn lane(&self, row: usize, pad: usize) -> Result<Self> {
        let (Backing::Static(layers), None) = (&self.backing, &self.positions) else {
            return Err(Error::Msg(
                "a sequence's own view needs a static cache with host positions".into(),
            ));
        };
        let delta = i32::try_from(pad).map_err(|_| Error::Msg("KV padding overflow".into()))?;
        Ok(Self {
            backing: Backing::Static(
                layers
                    .iter()
                    .map(|l| l.as_ref().map(|l| l.lane(row, pad)).transpose())
                    .collect::<Result<_>>()?,
            ),
            glimmer_packed: self.glimmer_packed.clone(),
            rope_delta: -delta,
            bytes_per_position: self.bytes_per_position,
            positions: None,
            lasting: None,
        })
    }

    /// Take over the `end` positions that every [`Self::lane`] has written.
    pub(crate) fn lanes_written(&mut self, end: usize) -> Result<()> {
        let Backing::Static(layers) = &mut self.backing else {
            return Err(Error::Msg("only a static cache has lanes".into()));
        };
        layers
            .iter_mut()
            .flatten()
            .try_for_each(|l| l.lanes_written(end))
    }

    /// This static cache staging its step positions on the device (sc-24441): the decoder writes
    /// K/V through [`KvCache::update_indexed`] at the staged start and attends with the
    /// length-aware decode attention, so a step reads no host-side position and the cache backs a
    /// CUDA-graph replay ([`DecodeCache::graph_support`] `Ok`). The buffers live on the first
    /// caching layer's device (the decoder refuses the path for a pipeline-sharded stack). A
    /// growing or paged backing is [`Error::Msg`].
    pub fn with_device_positions(mut self) -> Result<Self> {
        if self.block().is_some() {
            return Err(Error::Unsupported(
                "windowed KV needs absolute host positions".into(),
            ));
        }
        let Backing::Static(layers) = &self.backing else {
            return Err(Error::Msg(
                "StepKvCache: device positions need the static (preallocated) backing".into(),
            ));
        };
        let device = layers
            .iter()
            .flatten()
            .next()
            .map(|l| l.views(0).map(|(k, _)| k.device().clone()))
            .transpose()?
            .ok_or_else(|| Error::Msg("StepKvCache: no caching layer".into()))?;
        self.positions = Some(DevicePositions::new(&device)?);
        Ok(self)
    }

    /// The staged device positions, when this cache keeps them.
    pub fn device_positions(&self) -> Option<&DevicePositions> {
        self.positions.as_ref()
    }

    /// An existing paged cache behind the seam (see the module docs for why it is kept).
    pub fn paged(cache: PagedKvCache, layout: &KvLayout) -> Self {
        Self {
            glimmer_packed: None,
            backing: Backing::Paged(cache),
            rope_delta: 0,
            bytes_per_position: layout.bytes_per_position(),
            positions: None,
            lasting: None,
        }
    }

    /// The RoPE position delta the next step's tokens are shifted by (M-RoPE's `mrope_delta`;
    /// `0` for a text prompt).
    pub fn rope_delta(&self) -> i32 {
        self.rope_delta
    }

    /// Set the RoPE position delta (after a multimodal M-RoPE prefill).
    pub fn set_rope_delta(&mut self, delta: i32) {
        self.rope_delta = delta;
    }

    /// Positions a static backing can hold (`None` for the growing and paged backings).
    pub fn kv_capacity(&self) -> Option<usize> {
        match &self.backing {
            Backing::Static(layers) => layers.iter().flatten().map(|l| l.capacity()).next(),
            _ => None,
        }
    }

    /// The storage addresses of `layer`'s static `(keys, values)` buffers — the identity the
    /// pointer-stability gate and the CUDA-graph runner rely on. `None` for a non-static backing or
    /// a layer that caches nothing.
    pub fn storage_addresses(&self, layer: usize) -> Option<Result<(usize, usize)>> {
        match &self.backing {
            Backing::Static(layers) => layers
                .get(layer)
                .and_then(Option::as_ref)
                .map(|l| l.storage_addresses(0)),
            _ => None,
        }
    }

    /// The paged backing, when that is what this cache runs on.
    pub fn as_paged(&self) -> Option<&PagedKvCache> {
        match &self.backing {
            Backing::Paged(p) => Some(p),
            _ => None,
        }
    }

    /// `layer`'s cached `(keys, values)` over the live positions `[1, heads, len, dim]` — views of
    /// the cache's own storage (copy them to keep them past the next write) — or `None` for a
    /// layer that caches nothing (or has not been written). What the cross-turn prefix cache
    /// snapshots (sc-24437); a paged backing is [`Error::Unsupported`] (its blocks are shared
    /// through the pool's own copy-on-write, not snapshotted).
    /// For packed Glimmer global slots this returns raw (codes, metadata)
    /// so prefix snapshots preserve the exact representation.
    pub fn layer_kv(&self, layer: usize) -> Result<Option<(Tensor, Tensor)>> {
        match &self.backing {
            Backing::Static(layers) => layers
                .get(layer)
                .and_then(Option::as_ref)
                .map(|l| l.views(0))
                .transpose(),
            Backing::Growing(c) => Ok(c.peek(layer).cloned()),
            Backing::Paged(_) => Err(Error::Unsupported(
                "StepKvCache: a paged backing is not snapshotted by the prefix cache".into(),
            )),
        }
    }

    /// Make the room for later snapshots in this memory.
    pub(crate) fn keep_snapshots_in(&mut self, lasting: Option<Arc<dyn LastingMemory>>) {
        self.lasting = lasting;
    }

    pub(crate) fn lasting(&self) -> Option<&dyn LastingMemory> {
        self.lasting.as_deref()
    }

    /// Room for a prefix snapshot at `end`, for each layer, before any of them has reached it. A
    /// growing cache allocates in every layer anyway, so its layers get none.
    pub(crate) fn snapshot_room(&self, end: usize) -> Result<Vec<Option<(Tensor, Tensor)>>> {
        match &self.backing {
            Backing::Static(layers) => layers
                .iter()
                .map(|l| {
                    l.as_ref()
                        .map(|l| l.room(0, end, self.lasting()))
                        .transpose()
                })
                .collect(),
            _ => Ok(vec![None; KvCache::num_layers(self)]),
        }
    }

    /// Fill `layer`'s part of a [`Self::snapshot_room`] once that layer has written exactly the
    /// positions that the room is for.
    pub(crate) fn fill_snapshot_room(
        &self,
        layer: usize,
        room: &mut Option<(Tensor, Tensor)>,
    ) -> Result<()> {
        let Backing::Static(layers) = &self.backing else {
            *room = self.snapshot_layer(layer, usize::MAX)?;
            return Ok(());
        };
        match (&layers[layer], room) {
            (Some(l), Some(room)) => l.copy_into(0, room),
            _ => Ok(()),
        }
    }

    pub(crate) fn block(&self) -> Option<usize> {
        match &self.backing {
            Backing::Static(layers) => layers.iter().flatten().filter_map(|l| l.block()).min(),
            Backing::Growing(cache) => cache.block(),
            Backing::Paged(_) => None,
        }
    }

    fn append_storage(
        &mut self,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        match &mut self.backing {
            Backing::Growing(c) => c.update(layer, keys, values),
            Backing::Paged(c) => c.update(layer, keys, values),
            Backing::Static(layers) => Self::static_slot(layers, layer)?.update(0, keys, values),
        }
    }

    fn append_stored(&mut self, layer: usize, keys: &Tensor, values: &Tensor) -> Result<StoredKv> {
        match &mut self.backing {
            Backing::Growing(c) => c.update_stored(layer, keys, values),
            Backing::Paged(c) => c.update_stored(layer, keys, values),
            Backing::Static(layers) => {
                Self::static_slot(layers, layer)?.update_stored(0, keys, values)
            }
        }
    }

    fn static_slot(
        layers: &mut [Option<StaticKvCache>],
        layer: usize,
    ) -> Result<&mut StaticKvCache> {
        layers
            .get_mut(layer)
            .and_then(Option::as_mut)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "StepKvCache: layer {layer} has no static KV slot (it caches nothing)"
                ))
            })
    }

    /// A packed cache takes the plain writes of its local layers alone.
    fn check_plain_write(&self, layer: usize, keys: &Tensor, values: &Tensor) -> Result<()> {
        if self.glimmer_packed.is_some() {
            if self.glimmer_global(layer)? {
                return Err(Error::Msg(
                    "use append_glimmer_global for packed global KV".into(),
                ));
            }
            self.check_glimmer_write(layer, None, keys, values)?;
        }
        Ok(())
    }

    fn first_static(layers: &[Option<StaticKvCache>]) -> Option<&StaticKvCache> {
        layers.iter().flatten().next()
    }
}

/// A tree branch's kept rows (feature SW-F328): the branch's tree rows `path` (`path[0] == 0`,
/// increasing) as a u32 index into the `len - base` tree rows the cache holds past `base` after
/// the tree forward, checked against them.
pub(crate) fn tree_branch_rows(base: i32, path: &[usize], len: i32) -> Result<Vec<u32>> {
    if path.first() != Some(&0) || path.windows(2).any(|w| w[0] >= w[1]) {
        return Err(Error::Msg(format!(
            "tree branch {path:?} does not start at the anchor and increase"
        )));
    }
    let rows = i64::from(len) - i64::from(base);
    if base < 0 || path.last().is_some_and(|&r| r as i64 >= rows) {
        return Err(Error::Msg(format!(
            "tree branch {path:?} at base {base} past the {len} cached positions"
        )));
    }
    Ok(path.iter().map(|&r| r as u32).collect())
}

/// The branch `rows` of the tree rows past `base` in one layer's `[1, heads, len, dim]` keys and
/// values: only the tree's rows are copied out (contiguous), then gathered.
pub(crate) fn gather_tree_branch(
    k: &Tensor,
    v: &Tensor,
    base: i32,
    rows: &[u32],
) -> Result<(Tensor, Tensor)> {
    let base = base as usize;
    let idx = Tensor::from_slice(rows, rows.len(), k.device())?;
    let pick = |t: &Tensor| -> Result<Tensor> {
        let tail = t.narrow(2, base, t.dim(2)? - base)?.contiguous()?;
        Ok(tail.index_select(&idx, 2)?)
    };
    Ok((pick(k)?, pick(v)?))
}

impl KvCache for StepKvCache {
    fn restore_layer(
        &mut self,
        layer: usize,
        first: usize,
        keys: &Tensor,
        values: &Tensor,
    ) -> Result<()> {
        if self.glimmer_packed.is_some() {
            self.check_glimmer_write(layer, Some(first), keys, values)?;
        } else if Self::packed_glimmer_slot(keys, values) {
            return Err(Error::Msg(
                "cannot restore packed Glimmer KV to a dense cache".into(),
            ));
        }
        match &mut self.backing {
            Backing::Static(layers) => {
                let l = layers[layer]
                    .as_mut()
                    .ok_or_else(|| Error::Msg("missing KV slot".into()))?;
                l.restore_layer(0, first, keys, values)
            }
            Backing::Growing(c) => c.restore_layer(layer, first, keys, values),
            Backing::Paged(_) => Err(Error::Unsupported("paged KV restore".into())),
        }
    }
    fn update(&mut self, layer: usize, keys: &Tensor, values: &Tensor) -> Result<(Tensor, Tensor)> {
        self.check_plain_write(layer, keys, values)?;
        self.append_storage(layer, keys, values)
    }

    fn update_stored(&mut self, layer: usize, keys: &Tensor, values: &Tensor) -> Result<StoredKv> {
        self.check_plain_write(layer, keys, values)?;
        self.append_stored(layer, keys, values)
    }

    fn offset(&self) -> i32 {
        match &self.backing {
            Backing::Growing(c) => c.offset(),
            Backing::Paged(c) => c.offset(),
            Backing::Static(layers) => Self::first_static(layers).map_or(0, |l| l.offset()),
        }
    }

    fn batch_size(&self) -> i32 {
        match &self.backing {
            Backing::Growing(c) => c.batch_size(),
            Backing::Paged(c) => c.batch_size(),
            Backing::Static(layers) => Self::first_static(layers).map_or(0, |l| l.batch_size()),
        }
    }

    fn num_layers(&self) -> usize {
        match &self.backing {
            Backing::Growing(c) => c.num_layers(),
            Backing::Paged(c) => c.num_layers(),
            Backing::Static(layers) => layers.len(),
        }
    }

    fn retain_sequences(&mut self, keep: &[i32]) -> Result<()> {
        let bounded = self.positions.is_none() && self.block().is_some();
        match &mut self.backing {
            Backing::Static(layers) if bounded => layers
                .iter_mut()
                .flatten()
                .try_for_each(|l| l.compact_rows(keep)),
            Backing::Growing(c) => c.retain_sequences(keep),
            Backing::Paged(c) => c.retain_sequences(keep),
            Backing::Static(_) => Err(Error::Unsupported(
                "StepKvCache: a static backing does not compact its batch".into(),
            )),
        }
    }

    fn truncate(&mut self, len: i32) -> Result<()> {
        match &mut self.backing {
            Backing::Growing(c) => c.truncate(len),
            Backing::Paged(c) => c.truncate(len),
            Backing::Static(layers) => {
                for l in layers.iter().flatten() {
                    l.check_rollback(len.max(0) as usize)?;
                }
                for l in layers.iter_mut().flatten() {
                    l.truncate(len)?;
                }
                Ok(())
            }
        }
    }

    fn reset(&mut self) {
        match &mut self.backing {
            Backing::Growing(c) => c.reset(),
            Backing::Paged(c) => c.reset(),
            Backing::Static(layers) => layers.iter_mut().flatten().for_each(|l| l.reset()),
        }
        self.rope_delta = 0;
    }

    fn as_any_mut(&mut self) -> &mut dyn std::any::Any {
        self
    }

    /// The write at the device-staged step start (static backing with device positions only).
    fn update_indexed(
        &mut self,
        layer: usize,
        keys: &Tensor,
        values: &Tensor,
    ) -> Result<Option<IndexedKv>> {
        let (Backing::Static(layers), Some(positions)) = (&mut self.backing, &self.positions)
        else {
            return Ok(None);
        };
        let start = positions.start()?;
        let slot = Self::static_slot(layers, layer)?;
        let (keys, values) = slot.update_at(0, keys, values, &start)?;
        Ok(Some(IndexedKv {
            keys,
            values,
            start,
        }))
    }
}

impl DecodeCache for StepKvCache {
    #[cfg(all(test, feature = "model-inference-proof"))]
    fn glimmer_parity_cache(&mut self) -> Result<&mut StepKvCache> {
        Ok(self)
    }

    fn can_take_back(&self, n: usize) -> bool {
        self.block().is_none_or(|block| n <= block)
    }

    fn len(&self) -> i32 {
        KvCache::offset(self)
    }

    /// Exact for every backing: the growing cache narrows, the paged cache releases whole blocks
    /// (copy-on-write for a shared boundary block), the static cache moves its offset.
    fn rollback_to(&mut self, n: i32) -> Result<()> {
        let len = DecodeCache::len(self);
        if n < 0 || n > len {
            return Err(Error::Msg(format!(
                "StepKvCache: cannot roll back to {n} from {len} positions"
            )));
        }
        self.truncate(n)
    }

    fn reset(&mut self) {
        KvCache::reset(self)
    }

    fn memory(&self) -> CacheMemory {
        let live_bytes = match &self.backing {
            Backing::Growing(c) => {
                (0..c.num_layers())
                    .filter_map(|l| c.peek(l))
                    .fold(0usize, |acc, (k, v)| {
                        acc.saturating_add(tensor_bytes(k))
                            .saturating_add(tensor_bytes(v))
                    })
            }
            Backing::Static(layers) => layers
                .iter()
                .flatten()
                .fold(0usize, |acc, l| acc.saturating_add(l.bytes())),
            // The pool is shared; this sequence's share is the token slots it has reserved.
            Backing::Paged(c) => c.reserved_tokens().saturating_mul(self.bytes_per_position),
        };
        CacheMemory {
            live_bytes,
            checkpoint_bytes: 0,
        }
    }

    fn kv_kind(&self) -> KvCacheKind {
        match self.backing {
            Backing::Static(_) => KvCacheKind::Static,
            Backing::Growing(_) | Backing::Paged(_) => KvCacheKind::Growing,
        }
    }

    /// A CUDA-graph backing (stories sc-24134, sc-24441) exactly when it is the static backing
    /// with device positions: stable buffers, written at the device-staged start and attended up
    /// to it, with [`stage_positions`](DecodeCache::stage_positions) /
    /// [`replay_advance`](DecodeCache::replay_advance) doing a replayed step's host side. Declared
    /// otherwise so the runner refuses before any capture: the growing backing reallocates its K/V
    /// as it grows (`growing_kv`), the paged backing reserves blocks as it grows (`paged_kv`), and
    /// a static backing without device positions is written at its Rust-side offset
    /// (`positions_host_scalar`).
    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        match (&self.backing, &self.positions) {
            (Backing::Growing(_), _) => Err("growing_kv"),
            (Backing::Paged(_), _) => Err("paged_kv"),
            (Backing::Static(_), None) => Err("positions_host_scalar"),
            (Backing::Static(_), Some(_)) => Ok(()),
        }
    }

    /// The cache's own address folded with every static layer's K/V buffer addresses and the
    /// staged [`DevicePositions`] buffers — everything a captured step reads or writes — so a
    /// fresh cache moved into this one's place (a restored prefix) never replays a graph recorded
    /// against the old buffers (sc-24441). Stable across steps and rollbacks: the static buffers
    /// are written in place.
    fn graph_identity(&self) -> usize {
        use crate::primitives::decode_cache::fold_graph_identity;
        let mut id = self as *const Self as usize;
        if let Backing::Static(layers) = &self.backing {
            id = fold_graph_identity(
                id,
                layers
                    .iter()
                    .flatten()
                    .filter_map(|l| l.storage_addresses(0).ok()),
            );
        }
        if let Some(Ok(positions)) = self.positions.as_ref().map(DevicePositions::addresses) {
            id = fold_graph_identity(id, [positions]);
        }
        id
    }

    /// Stage the next step's start and RoPE positions (length + delta) on the device.
    fn stage_positions(&mut self) -> Result<()> {
        match &self.positions {
            Some(p) => p.stage(DecodeCache::len(self), self.rope_delta, None),
            None => Ok(()),
        }
    }

    /// The static and growing backings keep any branch (gather, then rewrite in place / append);
    /// a paged backing's blocks may be shared with other sequences and are not rewritten.
    fn tree_unsupported(&self) -> Option<&'static str> {
        if self.block().is_some() {
            return Some("retained KV needs a linear branch");
        }
        match self.backing {
            Backing::Paged(_) => Some("a paged KV cache cannot keep an arbitrary tree branch"),
            Backing::Static(_) | Backing::Growing(_) => None,
        }
    }

    /// Every caching layer gathers the branch's rows (copies), drops the tree's rows and writes
    /// the branch back at `base` — in place on the static backing (addresses unchanged).
    fn commit_tree(&mut self, base: i32, path: &[usize]) -> Result<()> {
        if let Some(why) = DecodeCache::tree_unsupported(self) {
            return Err(Error::Unsupported(why.into()));
        }
        let len = DecodeCache::len(self);
        let rows = tree_branch_rows(base, path, len)?;
        let mut kept = Vec::with_capacity(KvCache::num_layers(self));
        for layer in 0..KvCache::num_layers(self) {
            kept.push(match self.layer_kv(layer)? {
                Some((k, v)) => Some(gather_tree_branch(&k, &v, base, &rows)?),
                None => None,
            });
        }
        self.truncate(base)?;
        for (layer, kv) in kept.into_iter().enumerate() {
            if let Some((k, v)) = kv {
                KvCache::update(self, layer, &k, &v)?;
            }
        }
        Ok(())
    }

    /// A replayed step's host side: the capacity check and every static layer's length.
    fn replay_advance(&mut self, n: usize) -> Result<()> {
        match (&mut self.backing, &self.positions) {
            (Backing::Static(layers), Some(_)) => {
                for l in layers.iter().flatten() {
                    if l.offset() as usize + n > l.capacity() {
                        return Err(Error::KvCapacityExceeded {
                            requested: l.offset() as usize + n,
                            capacity: l.capacity(),
                        });
                    }
                }
                for l in layers.iter_mut().flatten() {
                    l.advance(n)?;
                }
                Ok(())
            }
            _ => Err(Error::Unsupported(
                "StepKvCache::replay_advance: only a static cache with device positions backs a \
                 graph replay"
                    .into(),
            )),
        }
    }
}

/// A `Send` wrapper over a non-paged [`StepKvCache`] (`Backing::Static` or `Backing::Growing`).
///
/// [`StepKvCache`] is `!Send` solely because its `Paged` variant holds `Rc<RefCell<BlockPool>>`.
/// Audio/stage engines whose trait seams require `Send` (e.g. `Stage1Model: Send`,
/// `Stage2Lm: Send`) only ever construct static preallocated caches. This wrapper enforces the
/// non-paged invariant at construction and across every mutable borrow (scrubbing any unexpected
/// paged replacement in a drop guard even across unwind), making `Send` sound.
#[derive(Debug)]
pub struct SendStaticStepKvCache(StepKvCache);

// SAFETY: Every field of `StepKvCache` except `Backing::Paged(PagedKvCache)` is `Send`
// (verified below at compile time). `SendStaticStepKvCache` can only be constructed from a
// non-paged `StepKvCache` and restores a non-paged backing in `Guard::drop` if a closure ever
// attempted to replace the inner cache with a paged one.
unsafe impl Send for SendStaticStepKvCache {}

const _: fn() = || {
    fn assert_send<T: Send>() {}
    assert_send::<ContiguousKvCache>();
    assert_send::<Vec<Option<StaticKvCache>>>();
    assert_send::<Option<DevicePositions>>();
    assert_send::<Option<Arc<dyn LastingMemory>>>();
    assert_send::<Option<glimmer_packed::Format>>();
    assert_send::<SendStaticStepKvCache>();
};

impl SendStaticStepKvCache {
    /// Wrap a non-paged [`StepKvCache`]. Fails with [`Error::Unsupported`] if `cache` is paged.
    pub fn try_new(cache: StepKvCache) -> Result<Self> {
        if cache.as_paged().is_some() {
            return Err(Error::Unsupported(
                "SendStaticStepKvCache cannot wrap a paged KV cache".into(),
            ));
        }
        Ok(Self(cache))
    }

    /// Borrow the underlying [`StepKvCache`] read-only.
    pub fn as_step(&self) -> &StepKvCache {
        &self.0
    }

    /// Run `f` with mutable access to the underlying [`StepKvCache`], guaranteeing the non-paged
    /// invariant holds when `f` returns or unwinds.
    pub fn with_step_mut<R>(&mut self, f: impl FnOnce(&mut StepKvCache) -> R) -> R {
        struct NonPagedGuard<'a>(&'a mut StepKvCache);
        impl Drop for NonPagedGuard<'_> {
            fn drop(&mut self) {
                if matches!(self.0.backing, Backing::Paged(_)) {
                    self.0.backing = Backing::Static(Vec::new());
                    self.0.positions = None;
                }
            }
        }
        let guard = NonPagedGuard(&mut self.0);
        f(guard.0)
    }

    /// Preallocated KV capacity in positions, if backed by static layers.
    pub fn kv_capacity(&self) -> Option<usize> {
        self.0.kv_capacity()
    }
}

impl DecodeCache for SendStaticStepKvCache {
    fn len(&self) -> i32 {
        DecodeCache::len(&self.0)
    }

    fn can_take_back(&self, tokens: usize) -> bool {
        self.0.can_take_back(tokens)
    }

    fn rollback_to(&mut self, n: i32) -> Result<()> {
        self.0.rollback_to(n)
    }

    fn reset(&mut self) {
        DecodeCache::reset(&mut self.0);
    }

    fn memory(&self) -> CacheMemory {
        self.0.memory()
    }

    fn kv_kind(&self) -> KvCacheKind {
        self.0.kv_kind()
    }

    fn graph_support(&self) -> std::result::Result<(), &'static str> {
        self.0.graph_support()
    }

    fn stage_positions(&mut self) -> Result<()> {
        self.0.stage_positions()
    }

    fn replay_advance(&mut self, n: usize) -> Result<()> {
        self.0.replay_advance(n)
    }

    fn graph_identity(&self) -> usize {
        self.0.graph_identity()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn layout() -> KvLayout {
        let shape = |kv_heads, key_dim, value_dim| {
            Some(LayerKvShape {
                retention: None,
                kv_heads,
                key_dim,
                value_dim,
                device: Device::Cpu,
            })
        };
        // A uniform layer, a wider (Gemma 4 full-attention-like) layer, an MLA-like layer with a
        // narrower value, and a KV-shared tail layer that caches nothing.
        KvLayout {
            layers: vec![shape(2, 4, 4), shape(1, 8, 8), shape(3, 6, 4), None],
            dtype: DType::F32,
        }
    }

    #[test]
    fn a_lane_fills_its_own_row_of_the_wave_as_a_cache_of_its_own() {
        let mut layout = layout();
        layout.layers.truncate(2);
        layout.layers[0].as_mut().unwrap().retention = Some((5, 3));
        let shapes = [(2, 4), (1, 8)];
        let first_head = |t: &Tensor| {
            let t = t.narrow(1, 0, 1).unwrap().narrow(3, 0, 1).unwrap();
            t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
        };
        let mut wave = StepKvCache::preallocated_batched(&layout, 2, 12).unwrap();
        // Twelve tokens, then eight behind four columns of padding.
        for (row, tokens) in [(0, 12), (1, 8)] {
            let mut lane = wave.lane(row, 12 - tokens).unwrap();
            let mut own = StepKvCache::preallocated(&layout, tokens).unwrap();
            for token in 0..tokens {
                for (layer, (heads, width)) in shapes.into_iter().enumerate() {
                    let value = (100 * (row + 1) + token) as f64;
                    let t = Tensor::ones((1, heads, 1, width), DType::F32, &Device::Cpu).unwrap();
                    let t = (t * value).unwrap();
                    let (k, v) = lane.update(layer, &t, &t).unwrap();
                    let (own_k, own_v) = own.update(layer, &t, &t).unwrap();
                    assert_eq!(first_head(&k), first_head(&own_k));
                    assert_eq!(first_head(&v), first_head(&own_v));
                }
                // The next token's position ignores the padding.
                assert_eq!(lane.offset() + lane.rope_delta(), token as i32 + 1);
            }
        }
        wave.lanes_written(12).unwrap();
        assert_eq!((wave.offset(), wave.batch_size()), (12, 2));
        // The local layer keeps its last seven columns.
        for (layer, first) in [(0, 5), (1, 0)] {
            let (k, v) = wave.layer_kv(layer).unwrap().unwrap();
            let want = (0..2).flat_map(|row| {
                (first..12).map(move |c| match (row, c) {
                    (1, 0..4) => 0.,
                    (1, _) => (200 + c - 4) as f32,
                    _ => (100 + c) as f32,
                })
            });
            let want = want.collect::<Vec<_>>();
            assert_eq!((first_head(&k), first_head(&v)), (want.clone(), want));
        }
        assert!(matches!(
            wave.lanes_written(13),
            Err(Error::KvCapacityExceeded { .. })
        ));
        assert!(StepKvCache::growing(&layout).lane(0, 0).is_err());
    }

    /// A step reads the buffers that the cache writes, without a copy, also after the ring wraps
    /// and after a rejected draft. A prefix snapshot shares nothing with them.
    #[test]
    fn a_stored_step_reads_the_live_ring() {
        use crate::decode::PrefixSnapshot;
        let mut layout = layout();
        layout.layers.truncate(2);
        layout.layers[0].as_mut().unwrap().retention = Some((5, 3));
        let mut cache = StepKvCache::preallocated(&layout, 29).unwrap();
        let mut copied = StepKvCache::preallocated(&layout, 29).unwrap();
        let address = [0, 1].map(|layer| cache.storage_addresses(layer).unwrap().unwrap());
        let mut value = 0.;
        let mut write = |cache: &mut StepKvCache, copied: &mut StepKvCache, rows: usize| {
            value += 100.;
            for (layer, heads, d) in [(0, 2, 4), (1, 1, 8)] {
                let t = Tensor::arange(0f32, (heads * rows * d) as f32, &Device::Cpu).unwrap();
                let t = ((t + value).unwrap().reshape((1, heads, rows, d))).unwrap();
                let v = (&t * -1.).unwrap();
                let before = crate::primitives::kv_materialize_count();
                let stored = cache.update_stored(layer, &t, &v).unwrap();
                assert_eq!(crate::primitives::kv_materialize_count(), before);
                let live = [&stored.keys, &stored.values]
                    .map(|t| crate::primitives::storage_address(t).unwrap());
                assert_eq!((live[0], live[1]), address[layer]);
                let (k, v) = copied.update(layer, &t, &v).unwrap();
                let size = stored.keys.dim(2).unwrap();
                assert_eq!(stored.held.len, k.dim(2).unwrap());
                for column in 0..stored.held.len {
                    let row = (stored.held.at + column) % size;
                    for (ring, copy) in [(&stored.keys, &k), (&stored.values, &v)] {
                        let ring = ring.narrow(2, row, 1).unwrap();
                        assert_eq!(host(&ring), host(&copy.narrow(2, column, 1).unwrap()));
                    }
                }
            }
        };
        for _ in 0..3 {
            write(&mut cache, &mut copied, 3);
        }
        let held = |entry: &crate::decode::PrefixEntry| {
            let crate::decode::PrefixEntry::Kv { layers, .. } = entry else {
                panic!("expected K and V")
            };
            let pairs = layers.iter().flatten().flat_map(|(k, v)| [k, v]);
            pairs.map(host).collect::<Vec<_>>()
        };
        let snapshot = cache.snapshot(9).unwrap();
        let kept = held(&snapshot);
        for rejected in [2, 1, 3, 2] {
            write(&mut cache, &mut copied, 3);
            let end = cache.offset() - rejected;
            for cache in [&mut cache, &mut copied] {
                KvCache::truncate(cache, end).unwrap();
            }
        }
        write(&mut cache, &mut copied, 1);
        assert_eq!(held(&snapshot), kept);
    }

    #[test]
    fn glimmer_batch_compaction_after_wrap_preserves_absolute_offset_and_rows() {
        let mut layout = layout();
        layout.layers.truncate(2);
        layout.layers[0].as_mut().unwrap().retention = Some((5, 3));
        let mut cache = StepKvCache::preallocated_batched(&layout, 3, 29).unwrap();
        for start in (0..12).step_by(3) {
            for (layer, heads, d) in [(0, 2, 4), (1, 1, 8)] {
                let vals = (0..3)
                    .flat_map(|b| (start..start + 3).map(move |i| (100 * b + i) as f32))
                    .collect::<Vec<_>>();
                let t = Tensor::from_vec(vals, (3, 1, 3, 1), &Device::Cpu)
                    .unwrap()
                    .broadcast_as((3, heads, 3, d))
                    .unwrap()
                    .contiguous()
                    .unwrap();
                cache.update(layer, &t, &t).unwrap();
            }
        }
        cache.retain_sequences(&[2, 0]).unwrap();
        assert_eq!(cache.offset(), 12);
        assert_eq!(cache.batch_size(), 2);
        for layer in 0..2 {
            let (k, v) = cache.layer_kv(layer).unwrap().unwrap();
            let first = if layer == 0 { 5 } else { 0 };
            for t in [k, v] {
                let got = t
                    .narrow(1, 0, 1)
                    .unwrap()
                    .narrow(3, 0, 1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                assert_eq!(
                    got,
                    [2, 0]
                        .into_iter()
                        .flat_map(|b| (first..12).map(move |i| (100 * b + i) as f32))
                        .collect::<Vec<_>>()
                );
            }
        }
        let t = Tensor::zeros((1, 2, 3, 4), DType::F32, &Device::Cpu).unwrap();
        assert!(StepKvCache::preallocated(&layout, 29)
            .unwrap()
            .restore_layer(0, 9, &t, &t)
            .is_err());
    }

    #[test]
    fn glimmer_retention_wrap_rollback_and_exact_prefix() {
        use crate::decode::PrefixSnapshot;
        let mut layout = layout();
        layout.layers.truncate(2);
        layout.layers[0].as_mut().unwrap().retention = Some((5, 3));
        let bytes = (7 + 29) * 8 * 2 * 4;
        assert_eq!(layout.static_bytes(29), bytes);
        let write = |cache: &mut StepKvCache, start: usize, n: usize| {
            for (layer, h, d) in [(0, 2, 4), (1, 1, 8)] {
                let t = Tensor::arange(start as u32, (start + n) as u32, &Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap()
                    .reshape((1, 1, n, 1))
                    .unwrap()
                    .broadcast_as((1, h, n, d))
                    .unwrap()
                    .contiguous()
                    .unwrap();
                let (k, v) = cache.update(layer, &t, &t).unwrap();
                for t in [k, v] {
                    let got = t
                        .narrow(1, 0, 1)
                        .unwrap()
                        .narrow(3, 0, 1)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    let end = start + n;
                    let first = if layer == 0 { end.saturating_sub(7) } else { 0 };
                    assert_eq!(got, (first..end).map(|i| i as f32).collect::<Vec<_>>());
                }
            }
        };
        for growing in [false, true] {
            let new_cache = || {
                if growing {
                    StepKvCache::growing(&layout)
                } else {
                    StepKvCache::preallocated(&layout, 29).unwrap()
                }
            };
            let mut cache = new_cache();
            if !growing {
                assert_eq!(cache.memory().live_bytes, bytes);
                assert_eq!(cache.kv_capacity(), Some(29));
            }
            assert!(cache.graph_support().is_err());
            assert!(cache.tree_unsupported().is_some());
            assert!(cache.can_take_back(3));
            assert!(!cache.can_take_back(4));
            for start in (0..21).step_by(3) {
                write(&mut cache, start, 3);
            }
            assert!(cache.rollback_to(17).is_err());
            assert_eq!(DecodeCache::len(&cache), 21);
            cache.rollback_to(18).unwrap();
            write(&mut cache, 18, 3);
            let snap = cache.snapshot(21).unwrap();
            assert!(cache.snapshot(20).is_err());
            assert!(new_cache().restore(&snap, 20).is_err());
            write(&mut cache, 21, 3);
            let mut restored = new_cache();
            restored.restore(&snap, 21).unwrap();
            assert_eq!(DecodeCache::len(&restored), 21);
            write(&mut restored, 21, 3);
            restored.rollback_to(0).unwrap();
            write(&mut restored, 0, 1);
        }
    }

    /// Room for a snapshot that is made before the rows are written takes the bits of a copy that
    /// is made after them, before and after the ring of a local layer wraps.
    #[test]
    fn a_snapshot_room_fills_with_the_rows_of_its_end() {
        let mut layout = layout();
        layout.layers.truncate(2);
        layout.layers[0].as_mut().unwrap().retention = Some((5, 3));
        let write = |cache: &mut StepKvCache, start: usize| {
            for (layer, h, d) in [(0, 2, 4), (1, 1, 8)] {
                let [k, v] = [0, 500].map(|kind| step(h, 3, d, (start * 100 + kind) as f32));
                cache.update(layer, &k, &v).unwrap();
            }
        };
        for (growing, from, end) in [
            (false, 0, 6),
            (false, 0, 21),
            (false, 12, 18),
            (true, 0, 21),
        ] {
            let mut cache = if growing {
                StepKvCache::growing(&layout)
            } else {
                StepKvCache::preallocated(&layout, 29).unwrap()
            };
            (0..from).step_by(3).for_each(|at| write(&mut cache, at));
            let mut room = cache.snapshot_room(end).unwrap();
            assert_eq!(room.iter().all(Option::is_some), !growing);
            (from..end).step_by(3).for_each(|at| write(&mut cache, at));
            for (layer, room) in room.iter_mut().enumerate() {
                cache.fill_snapshot_room(layer, room).unwrap();
                let (k, v) = cache.snapshot_layer(layer, end).unwrap().unwrap();
                let room = room.as_ref().unwrap();
                assert_eq!((k.dims(), v.dims()), (room.0.dims(), room.1.dims()));
                assert_eq!((host(&k), host(&v)), (host(&room.0), host(&room.1)));
            }
            write(&mut cache, end);
            if !growing {
                let late = cache.fill_snapshot_room(1, &mut room[1]);
                assert!(late.is_err(), "the layer has run past the end");
            }
        }
    }

    /// The room for a snapshot, and a snapshot of the whole cache, are in the memory for snapshots as
    /// far as that goes, and otherwise in ordinary memory. The bits are those of any snapshot.
    #[test]
    fn snapshots_are_in_the_lasting_memory() {
        use crate::{decode::prefix::PrefixSnapshot, primitives::lasting::Few};
        let mut layout = layout();
        layout.layers.truncate(2);
        for left in [0, 3, 9] {
            let mut cache = StepKvCache::preallocated(&layout, 29).unwrap();
            for (layer, h, d) in [(0, 2, 4), (1, 1, 8)] {
                let [k, v] = [0., 500.].map(|phase| step(h, 21, d, phase));
                cache.update(layer, &k, &v).unwrap();
            }
            let expected = cache.snapshot(21).unwrap();
            let expected: Vec<_> = expected.tensors_for_test().map(host).collect();
            let ordinary = cache.lasting_snapshot(21).unwrap();
            assert!(ordinary.tensors_for_test().map(host).eq(expected.clone()));
            for whole in [false, true] {
                let few = Few::new(left);
                cache.keep_snapshots_in(Some(few.clone()));
                let snapshot = if whole {
                    cache.lasting_snapshot(21).unwrap()
                } else {
                    let mut room = cache.snapshot_room(21).unwrap();
                    for (layer, room) in room.iter_mut().enumerate() {
                        cache.fill_snapshot_room(layer, room).unwrap();
                    }
                    cache.snapshot_of(room, 21)
                };
                let tensors: Vec<_> = snapshot.tensors_for_test().collect();
                let address = |t: &&Tensor| crate::primitives::storage_address(t).unwrap();
                let addresses: Vec<_> = tensors.iter().map(address).collect();
                assert_eq!(addresses.len(), 4);
                assert_eq!(*few.made.lock().unwrap(), addresses[..left.min(4)]);
                assert!(tensors.into_iter().map(host).eq(expected.clone()));
            }
        }
    }

    fn step(h: usize, s: usize, d: usize, phase: f32) -> Tensor {
        Tensor::arange(0f32, (h * s * d) as f32, &Device::Cpu)
            .unwrap()
            .affine(1.0, phase as f64)
            .unwrap()
            .reshape((1, h, s, d))
            .unwrap()
    }

    fn feed(cache: &mut StepKvCache, s: usize, phase: f32) -> Vec<(Tensor, Tensor)> {
        [(0usize, 2usize, 4usize, 4usize), (1, 1, 8, 8), (2, 3, 6, 4)]
            .iter()
            .map(|&(layer, h, dk, dv)| {
                cache
                    .update(layer, &step(h, s, dk, phase), &step(h, s, dv, phase + 0.5))
                    .unwrap()
            })
            .collect()
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    /// SW-F328: committing a tree branch on either backing leaves exactly the cache a linear
    /// write of the branch leaves (KV-cache ops only, no model), and malformed branches are
    /// refused; a paged backing refuses trees by name.
    #[test]
    fn a_committed_tree_branch_equals_writing_the_branch_linearly() {
        let pick = |t: &Tensor, rows: &[u32]| {
            t.index_select(&Tensor::new(rows, &Device::Cpu).unwrap(), 2)
                .unwrap()
        };
        for static_backing in [false, true] {
            let fresh = || {
                if static_backing {
                    StepKvCache::preallocated(&layout(), 16).unwrap()
                } else {
                    StepKvCache::growing(&layout())
                }
            };
            assert_eq!(DecodeCache::tree_unsupported(&fresh()), None);
            // Prefix of 3, then a 5-row tree (anchor + 4 candidates); keep rows [0, 2, 4].
            let mut tree = fresh();
            feed(&mut tree, 3, 0.0);
            feed(&mut tree, 5, 100.0);
            tree.commit_tree(3, &[0, 2, 4]).unwrap();
            assert_eq!(DecodeCache::len(&tree), 6);
            let mut linear = fresh();
            feed(&mut linear, 3, 0.0);
            for (layer, h, dk, dv) in [(0usize, 2usize, 4usize, 4usize), (1, 1, 8, 8), (2, 3, 6, 4)]
            {
                let (k, v) = (step(h, 5, dk, 100.0), step(h, 5, dv, 100.5));
                linear
                    .update(layer, &pick(&k, &[0, 2, 4]), &pick(&v, &[0, 2, 4]))
                    .unwrap();
            }
            for layer in 0..3 {
                let (a, b) = (
                    tree.layer_kv(layer).unwrap().unwrap(),
                    linear.layer_kv(layer).unwrap().unwrap(),
                );
                assert_eq!(
                    host(&a.0),
                    host(&b.0),
                    "static={static_backing} layer {layer}"
                );
                assert_eq!(
                    host(&a.1),
                    host(&b.1),
                    "static={static_backing} layer {layer}"
                );
            }
            for bad in [&[1usize, 2][..], &[0, 2, 2], &[0, 3]] {
                let mut c = fresh();
                feed(&mut c, 3, 0.0);
                feed(&mut c, 3, 1.0);
                assert!(c.commit_tree(3, bad).is_err(), "{bad:?}");
            }
            // An abort drops every tree row.
            let mut c = fresh();
            feed(&mut c, 3, 0.0);
            feed(&mut c, 4, 1.0);
            c.abort_tree(3).unwrap();
            assert_eq!(DecodeCache::len(&c), 3);
        }
    }

    #[test]
    fn layout_prices_every_caching_layer_and_skips_the_shared_tail() {
        let l = layout();
        assert_eq!(l.bytes_per_position(), (2 * 8 + 16 + 3 * 10) * 4);
        assert_eq!(l.static_bytes(5), 5 * l.bytes_per_position());
        // The widest single layer: the MLA-like 3 × max(6, 4) = 18 beats 2 × 4 and 1 × 8.
        assert_eq!(l.widest_layer(), (3, 6));
        let cache = StepKvCache::preallocated(&l, 5).unwrap();
        assert_eq!(cache.memory().live_bytes, l.static_bytes(5));
        assert_eq!(cache.kv_capacity(), Some(5));
        assert_eq!(cache.kv_kind(), KvCacheKind::Static);
        assert!(
            cache.storage_addresses(3).is_none(),
            "the tail caches nothing"
        );
        assert!(StepKvCache::preallocated(&l, 0).is_err());
    }

    /// The admission pair is one layer's `(kv_heads, head width)`, never the head count of one
    /// layer type crossed with the width of another: on a Gemma 4 12B-style stack (sliding 8×256,
    /// full `k_eq_v` 1×512) the independent maxima (8×512) would price twice what any layer holds.
    #[test]
    fn widest_layer_is_one_layers_geometry() {
        let shape = |kv_heads, dim| {
            Some(LayerKvShape {
                retention: None,
                kv_heads,
                key_dim: dim,
                value_dim: dim,
                device: Device::Cpu,
            })
        };
        let layout = |layers| KvLayout {
            layers,
            dtype: DType::BF16,
        };
        // Sliding layers win: 8 × 256 = 2048 against the full layers' 1 × 512.
        let gemma4_12b = layout(vec![shape(8, 256), shape(8, 256), shape(1, 512), None]);
        let (h, d) = gemma4_12b.widest_layer();
        assert_eq!((h, d), (8, 256));
        // The scalar geometry prices every caching layer at the widest one — no more.
        let caching = gemma4_12b.layers.iter().flatten().count();
        assert_eq!(
            caching * h * d * 2 * 2,
            3 * 2048 * 2 * 2,
            "no inflation past the widest layer"
        );
        assert!(caching * h * d * 2 * 2 >= gemma4_12b.bytes_per_position());
        // Full layers win when their product is larger: 4 × 512 = 2048 > 8 × 128 = 1024.
        let full_wider = layout(vec![shape(8, 128), shape(4, 512), shape(8, 128)]);
        assert_eq!(full_wider.widest_layer(), (4, 512));
        assert!(3 * 4 * 512 * 2 * 2 >= full_wider.bytes_per_position());
        assert_eq!(layout(vec![None, None]).widest_layer(), (0, 0));
    }

    /// The three backings hold the same K/V through writes and rollbacks; the static one never
    /// moves its buffers.
    #[test]
    fn backings_agree_through_writes_and_rollback() {
        let l = layout();
        let mut fixed = StepKvCache::preallocated(&l, 16).unwrap();
        let mut growing = StepKvCache::growing(&l);
        let addresses = fixed.storage_addresses(0).unwrap().unwrap();
        for (s, phase) in [(4usize, 0.0f32), (1, 10.0), (3, 20.0)] {
            let a = feed(&mut fixed, s, phase);
            let b = feed(&mut growing, s, phase);
            for ((ak, av), (bk, bv)) in a.iter().zip(&b) {
                assert_eq!(host(ak), host(bk));
                assert_eq!(host(av), host(bv));
            }
        }
        assert_eq!(DecodeCache::len(&fixed), 8);
        assert_eq!(DecodeCache::len(&growing), 8);
        fixed.rollback_to(5).unwrap();
        growing.rollback_to(5).unwrap();
        assert!(fixed.rollback_to(6).is_err(), "past the end");
        let a = feed(&mut fixed, 2, 30.0);
        let b = feed(&mut growing, 2, 30.0);
        for ((ak, _), (bk, _)) in a.iter().zip(&b) {
            assert_eq!(ak.dims()[2], 7);
            assert_eq!(host(ak), host(bk));
        }
        assert_eq!(fixed.storage_addresses(0).unwrap().unwrap(), addresses);
        assert_eq!(growing.kv_kind(), KvCacheKind::Growing);
        assert!(growing.memory().live_bytes > 0);
        assert!(fixed
            .update(3, &step(1, 1, 4, 0.0), &step(1, 1, 4, 0.0))
            .is_err());
        growing.set_rope_delta(-3);
        DecodeCache::reset(&mut growing);
        assert_eq!(DecodeCache::len(&growing), 0);
        assert_eq!(growing.rope_delta(), 0);
    }

    /// sc-24441: a static cache with device positions writes each step at the start it staged
    /// on the device (the same rows the host-offset write lands), hands back the whole buffers,
    /// declares itself a graph backing, and a replay's host side advances every layer — refusing
    /// past the capacity. Other backings have no indexed write and cannot replay.
    #[test]
    fn device_positions_write_at_the_staged_start_and_replay_advances() {
        let l = layout();
        let mut staged = StepKvCache::preallocated(&l, 16)
            .unwrap()
            .with_device_positions()
            .unwrap();
        let mut plain = StepKvCache::preallocated(&l, 16).unwrap();
        assert_eq!(staged.graph_support(), Ok(()));
        assert_eq!(plain.graph_support(), Err("positions_host_scalar"));
        let shapes = [(0usize, 2usize, 4usize, 4usize), (1, 1, 8, 8), (2, 3, 6, 4)];
        for (s, phase) in [(4usize, 0.0f32), (1, 10.0), (3, 20.0)] {
            staged.stage_positions().unwrap();
            for &(layer, h, dk, dv) in &shapes {
                let (k, v) = (step(h, s, dk, phase), step(h, s, dv, phase + 0.5));
                let kv = staged.update_indexed(layer, &k, &v).unwrap().unwrap();
                let (pk, pv) = plain.update(layer, &k, &v).unwrap();
                assert_eq!(kv.keys.dim(2).unwrap(), 16, "the whole buffer");
                let len = pk.dim(2).unwrap();
                assert_eq!(host(&kv.keys.narrow(2, 0, len).unwrap()), host(&pk));
                assert_eq!(host(&kv.values.narrow(2, 0, len).unwrap()), host(&pv));
                assert_eq!(
                    kv.start.to_vec1::<u32>().unwrap(),
                    vec![(len - s) as u32],
                    "written at the staged start"
                );
            }
        }
        assert_eq!(DecodeCache::len(&staged), 8);
        staged.replay_advance(3).unwrap();
        assert_eq!(DecodeCache::len(&staged), 11);
        assert!(matches!(
            staged.replay_advance(6),
            Err(Error::KvCapacityExceeded { .. })
        ));
        assert_eq!(
            DecodeCache::len(&staged),
            11,
            "refused before any layer moved"
        );
        assert!(plain.replay_advance(1).is_err());
        let mut growing = StepKvCache::growing(&l);
        assert!(growing
            .update_indexed(0, &step(2, 1, 4, 0.0), &step(2, 1, 4, 0.0))
            .unwrap()
            .is_none());
        assert!(StepKvCache::growing(&l).with_device_positions().is_err());
    }

    /// sc-24441: the graph identity follows the buffers a captured step touches — stable across
    /// steps and rollbacks, but a fresh static cache moved into the same place (fresh K/V) or
    /// fresh position buffers read as a different identity, so the runner never replays a graph
    /// into freed buffers.
    #[test]
    fn graph_identity_follows_the_kv_and_position_buffers() {
        let l = layout();
        let mut cache = StepKvCache::preallocated(&l, 16).unwrap();
        feed(&mut cache, 3, 0.0);
        let identity = cache.graph_identity();
        feed(&mut cache, 1, 1.0);
        cache.rollback_to(2).unwrap();
        assert_eq!(identity, cache.graph_identity(), "stable");
        // A fresh cache in the same place: only its static K/V buffers differ.
        cache = StepKvCache::preallocated(&l, 16).unwrap();
        assert_ne!(identity, cache.graph_identity(), "fresh K/V buffers");

        let mut cache = StepKvCache::preallocated(&l, 16)
            .unwrap()
            .with_device_positions()
            .unwrap();
        let identity = cache.graph_identity();
        // The same K/V buffers with fresh position buffers.
        cache.positions = Some(DevicePositions::new(&Device::Cpu).unwrap());
        assert_ne!(identity, cache.graph_identity(), "fresh position buffers");

        // A prefix restore (sc-24437): a fresh cache seeded with the live cache's prefix and
        // moved into its place holds the same positions in different buffers.
        use crate::decode::prefix::PrefixSnapshot;
        let fresh = || {
            StepKvCache::preallocated(&l, 16)
                .unwrap()
                .with_device_positions()
                .unwrap()
        };
        let mut cache = fresh();
        feed(&mut cache, 3, 0.0);
        let identity = cache.graph_identity();
        let entry = cache.snapshot(3).unwrap();
        let mut restored = fresh();
        restored.restore(&entry, 3).unwrap();
        cache = restored;
        assert_eq!(DecodeCache::len(&cache), 3);
        assert_ne!(
            identity,
            cache.graph_identity(),
            "a restored cache in its place"
        );
    }

    /// The paged backing sits behind the same seam: exact rollback, memory as reserved slots.
    #[test]
    fn paged_backing_rolls_back_exactly() {
        let uniform = KvLayout {
            layers: vec![
                Some(LayerKvShape {
                    retention: None,
                    kv_heads: 2,
                    key_dim: 4,
                    value_dim: 4,
                    device: Device::Cpu,
                });
                2
            ],
            dtype: DType::F32,
        };
        let mut paged = StepKvCache::paged(PagedKvCache::new(2, 4), &uniform);
        let mut growing = StepKvCache::growing(&uniform);
        // SW-F328: a paged backing never keeps a tree branch, by name.
        assert!(DecodeCache::tree_unsupported(&paged).is_some());
        assert!(paged.commit_tree(0, &[0]).is_err());
        for cache in [&mut paged, &mut growing] {
            for layer in 0..2 {
                cache
                    .update(layer, &step(2, 6, 4, 0.0), &step(2, 6, 4, 1.0))
                    .unwrap();
            }
            cache.rollback_to(3).unwrap();
        }
        assert!(paged.as_paged().is_some());
        assert_eq!(DecodeCache::len(&paged), 3);
        let (pk, _) = paged
            .update(0, &step(2, 1, 4, 9.0), &step(2, 1, 4, 9.0))
            .unwrap();
        let (gk, _) = growing
            .update(0, &step(2, 1, 4, 9.0), &step(2, 1, 4, 9.0))
            .unwrap();
        assert_eq!(host(&pk), host(&gk));
        assert_eq!(paged.kv_kind(), KvCacheKind::Growing);
        assert_eq!(
            paged.memory().live_bytes,
            paged.as_paged().unwrap().reserved_tokens() * uniform.bytes_per_position()
        );
    }

    #[test]
    fn send_static_step_kv_cache_wraps_static_and_refuses_paged() {
        let uniform = KvLayout {
            layers: vec![
                Some(LayerKvShape {
                    retention: None,
                    kv_heads: 2,
                    key_dim: 4,
                    value_dim: 4,
                    device: Device::Cpu,
                });
                2
            ],
            dtype: DType::F32,
        };
        let paged = StepKvCache::paged(PagedKvCache::new(2, 4), &uniform);
        assert!(matches!(
            SendStaticStepKvCache::try_new(paged),
            Err(Error::Unsupported(_))
        ));

        let batched = StepKvCache::preallocated_batched(&uniform, 2, 16)
            .unwrap()
            .with_device_positions()
            .unwrap();
        let mut send_cache = SendStaticStepKvCache::try_new(batched).unwrap();
        assert_eq!(send_cache.kv_capacity(), Some(16));
        assert_eq!(send_cache.len(), 0);
        assert_eq!(send_cache.kv_kind(), KvCacheKind::Static);
        let id_before = send_cache.graph_identity();
        send_cache.replay_advance(3).unwrap();
        assert_eq!(send_cache.len(), 3);
        send_cache.rollback_to(1).unwrap();
        assert_eq!(send_cache.len(), 1);
        assert_eq!(send_cache.graph_identity(), id_before);
        DecodeCache::reset(&mut send_cache);
        assert_eq!(send_cache.len(), 0);
    }
}
