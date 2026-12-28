//! Optional global KV from the pinned Glimmer QAT specifications. Each
//! [batch, head, position] stores K then V, split into a U8 code buffer
//! and either INT4 FP16 (scale, offset) pairs or NVFP4 E4M3fn scale
//! bytes. The NVFP4 serving package defaults to BF16. Only the explicit
//! NVFP4 constructors opt into unit-global cache scaling. The existing cache
//! owns both buffers so rollbacks, batch compaction and prefix restores
//! always move complete groups. No dense tail is retained.
use super::{Backing, KvLayout, StepKvCache, StoredKv};
use crate::error::{Error, Result};
use candle_core::{DType, Tensor};
use candle_layers::glimmer_int4::{decode_fractional, round_ties_even};
use candle_quant_kernels::{nvfp4_kv, NVFP4_BLOCK};
use core_llm::glimmer::{
    int4::{KV_GROUP, KV_METADATA, KV_TILE, MIN_SCALE},
    Attention, Config, Tier, HEAD_DIM, KV_HEADS, MAX_POSITION_EMBEDDINGS, NUM_LAYERS,
    SLIDING_WINDOW,
};
use std::ops::Range;

// Growing caches have no preallocated buffers to check against. Keep
// their intended devices too, so a prefix cannot silently change them.
#[derive(Clone)]
pub(super) struct Format {
    config: Config,
    devices: Vec<candle_core::Device>,
}

impl Format {
    pub(super) fn new(config: Config, layout: &KvLayout) -> Self {
        Self {
            config,
            devices: layout
                .layers
                .iter()
                .flatten()
                .map(|s| s.device.clone())
                .collect(),
        }
    }
}

type Storage = ((usize, DType), (usize, DType));
const INT4: Storage = ((HEAD_DIM, DType::U8), (KV_METADATA, DType::F16));
const NVFP4_METADATA: usize = 2 * HEAD_DIM / NVFP4_BLOCK;
const NVFP4: Storage = ((HEAD_DIM, DType::U8), (NVFP4_METADATA, DType::U8));

pub(super) fn storage(tier: Tier) -> Result<Storage> {
    match tier {
        Tier::Int4 => Ok(INT4),
        Tier::Nvfp4 => Ok(NVFP4),
        Tier::Bf16 => Err(Error::Config("BF16 Glimmer has no packed cache".into())),
    }
}

impl KvLayout {
    /// Physical resident bytes including the local rollback allowance. The
    /// caller separately prices projection, packing and attention scratch.
    pub fn glimmer_int4_static_bytes(
        &self,
        config: Config,
        batch: usize,
        capacity: usize,
    ) -> Result<usize> {
        self.glimmer_packed_bytes(config, Tier::Int4, batch, capacity)
    }

    /// NVFP4 stores 128 code bytes and 16 E4M3fn bytes per KV head and
    /// position. There is no global scale tensor or padded scale atom.
    pub fn glimmer_nvfp4_static_bytes(
        &self,
        config: Config,
        batch: usize,
        capacity: usize,
    ) -> Result<usize> {
        self.glimmer_packed_bytes(config, Tier::Nvfp4, batch, capacity)
    }

    fn glimmer_packed_bytes(
        &self,
        config: Config,
        tier: Tier,
        batch: usize,
        capacity: usize,
    ) -> Result<usize> {
        // Tests at the full width run the first layers of the model alone.
        let some_layers = cfg!(test) && self.layers.len() < NUM_LAYERS;
        if config.tier() != tier
            || self.dtype != DType::BF16
            || (self.layers.len() != NUM_LAYERS && !some_layers)
            || batch == 0
            || !(1..=MAX_POSITION_EMBEDDINGS).contains(&capacity)
        {
            return Err(Error::Config(
                format!("Glimmer {tier:?} KV requires a matching checkpoint, BF16 layout and valid capacity"),
            ));
        }
        let ((kd, kt), (vd, vt)) = storage(tier)?;
        let packed_row = KV_HEADS * (kd * kt.size_in_bytes() + vd * vt.size_in_bytes());
        let mut bytes = 0usize;
        for (layer, slot) in self.layers.iter().enumerate() {
            let slot = slot
                .as_ref()
                .ok_or_else(|| Error::Config("missing Glimmer KV slot".into()))?;
            let local = matches!(config.attention(layer), Ok(Attention::Local));
            if (slot.kv_heads, slot.key_dim, slot.value_dim) != (KV_HEADS, HEAD_DIM, HEAD_DIM)
                || match slot.retention {
                    Some((window, block)) => !local || window != SLIDING_WINDOW || block == 0,
                    None => local,
                }
            {
                return Err(Error::Config(format!(
                    "invalid Glimmer KV layout at layer {layer}"
                )));
            }
            let row = if local {
                2 * KV_HEADS * HEAD_DIM * self.dtype.size_in_bytes()
            } else {
                packed_row
            };
            bytes = bytes.saturating_add(slot.rows(capacity).saturating_mul(row));
        }
        Ok(bytes.saturating_mul(batch))
    }

    fn require_nvfp4_kv(&self) -> Result<()> {
        for slot in self
            .layers
            .iter()
            .flatten()
            .filter(|s| s.retention.is_none())
        {
            nvfp4_kv::require(&slot.device).map_err(|e| Error::Unsupported(e.to_string()))?;
        }
        Ok(())
    }
}

impl StepKvCache {
    /// Opt in explicitly. Local layers retain BF16 and their existing ring.
    pub fn glimmer_int4_preallocated(
        config: Config,
        layout: &KvLayout,
        batch: usize,
        capacity: usize,
    ) -> Result<Self> {
        layout.glimmer_int4_static_bytes(config, batch, capacity)?;
        Self::allocate(layout, batch, capacity, Some(config))
    }

    /// Same representation on the growing backing used for reference and
    /// multimodal requests. Prefix restore consumes the packed bytes verbatim.
    pub fn glimmer_int4_growing(config: Config, layout: &KvLayout) -> Result<Self> {
        layout.glimmer_int4_static_bytes(config, 1, 1)?;
        Ok(Self::growing_glimmer_validated(config, layout))
    }

    /// Explicit opt-in. Require both native kernels before allocating any
    /// buffers. The serving default stays on the ordinary BF16 path.
    pub fn glimmer_nvfp4_preallocated(
        config: Config,
        layout: &KvLayout,
        batch: usize,
        capacity: usize,
    ) -> Result<Self> {
        layout.glimmer_nvfp4_static_bytes(config, batch, capacity)?;
        layout.require_nvfp4_kv()?;
        Self::allocate(layout, batch, capacity, Some(config))
    }

    pub fn glimmer_nvfp4_growing(config: Config, layout: &KvLayout) -> Result<Self> {
        layout.glimmer_nvfp4_static_bytes(config, 1, 1)?;
        layout.require_nvfp4_kv()?;
        Ok(Self::growing_glimmer_validated(config, layout))
    }

    /// The provider already validated this immutable layout and the
    /// device kernels at bind time, before creating its first cache.
    pub(crate) fn growing_glimmer_validated(config: Config, layout: &KvLayout) -> Self {
        let mut cache = Self::growing(layout);
        cache.glimmer_packed = Some(Format::new(config, layout));
        cache
    }

    pub fn glimmer_packed_tier(&self) -> Option<Tier> {
        self.glimmer_packed.as_ref().map(|fmt| fmt.config.tier())
    }

    pub fn is_glimmer_int4(&self) -> bool {
        self.glimmer_packed_tier() == Some(Tier::Int4)
    }

    // U8/U8 alone does not identify a packed NVFP4 slot. Check the
    // widths as well to avoid interpreting unrelated symmetric buffers.
    pub(crate) fn packed_glimmer_slot(k: &Tensor, v: &Tensor) -> bool {
        k.dtype() == DType::U8
            && (v.dtype() == DType::F16
                || (v.dtype() == DType::U8
                    && k.dims().last() == Some(&HEAD_DIM)
                    && v.dims().last() == Some(&NVFP4_METADATA)))
    }

    /// Preflight every layer before restoring any local rows. A rejected
    /// snapshot must leave the empty target available for a fresh prefill.
    pub(crate) fn check_glimmer_prefix(
        &self,
        layers: &[Option<(Tensor, Tensor)>],
        len: usize,
    ) -> Result<()> {
        if layers.len() != NUM_LAYERS
            || !(1..=self.kv_capacity().unwrap_or(MAX_POSITION_EMBEDDINGS)).contains(&len)
        {
            return Err(Error::Msg(
                "invalid packed Glimmer prefix capacity or layer count".into(),
            ));
        }
        let mut batch = None;
        for (layer, pair) in layers.iter().enumerate() {
            let (k, v) = pair
                .as_ref()
                .ok_or_else(|| Error::Msg("missing packed Glimmer prefix layer".into()))?;
            let global = self.glimmer_global(layer)?;
            let (b, _, rows, _) = k.dims4()?;
            let min_rows = if global {
                len
            } else {
                len.min(SLIDING_WINDOW - 1)
            };
            if !(min_rows..=len).contains(&rows) || batch.replace(b).is_some_and(|n| n != b) {
                return Err(Error::Msg("inconsistent packed Glimmer prefix".into()));
            }
            self.check_glimmer_write(layer, Some(len - rows), k, v)?;
        }
        Ok(())
    }

    /// An append starts at this layer's absolute end, which may differ
    /// from layer zero during a step. A restore seeds a new origin and
    /// must fit the destination before changing any ring cursor.
    pub(super) fn check_glimmer_write(
        &self,
        layer: usize,
        restore_first: Option<usize>,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<()> {
        let global = self.glimmer_global(layer)?;
        let format = self
            .glimmer_packed
            .as_ref()
            .ok_or_else(|| Error::Msg("missing Glimmer cache format".into()))?;
        if !format
            .devices
            .get(layer)
            .is_some_and(|d| d.same_device(k.device()))
        {
            return Err(Error::Msg(format!(
                "wrong Glimmer KV device at layer {layer}"
            )));
        }
        let shape = if global && restore_first.is_some() {
            storage(format.config.tier())?
        } else {
            ((HEAD_DIM, DType::BF16), (HEAD_DIM, DType::BF16))
        };
        check_pair(k, v, shape)?;
        let (prior, capacity) = match &self.backing {
            Backing::Growing(cache) => (cache.layer_offset(layer), MAX_POSITION_EMBEDDINGS),
            Backing::Static(slots) => {
                let slot = slots[layer]
                    .as_ref()
                    .ok_or_else(|| Error::Msg("missing Glimmer KV slot".into()))?;
                if restore_first.is_some() {
                    // batch_size() reports zero before the first write. Inspect
                    // the actual empty buffers, including their device.
                    let (keys, values) = slot.views(0)?;
                    for (src, dst) in [(k, keys), (v, values)] {
                        if src.dims()[..2] != dst.dims()[..2]
                            || src.dims()[3] != dst.dims()[3]
                            || src.dtype() != dst.dtype()
                            || !src.device().same_device(dst.device())
                        {
                            return Err(Error::Msg(format!(
                                "Glimmer prefix does not fit layer {layer}"
                            )));
                        }
                    }
                }
                (
                    slot.layer_offset(0),
                    slot.capacity().min(MAX_POSITION_EMBEDDINGS),
                )
            }
            Backing::Paged(_) => return Err(Error::Unsupported("paged packed Glimmer KV".into())),
        };
        if restore_first.is_some_and(|first| prior != 0 || (global && first != 0)) {
            return Err(Error::Msg("invalid Glimmer prefix origin".into()));
        }
        let requested = restore_first.unwrap_or(prior).saturating_add(k.dims()[2]);
        if requested > capacity {
            return Err(Error::KvCapacityExceeded {
                requested,
                capacity,
            });
        }
        Ok(())
    }

    pub(super) fn glimmer_global(&self, layer: usize) -> Result<bool> {
        match self
            .glimmer_packed
            .as_ref()
            .map(|fmt| fmt.config.attention(layer))
        {
            Some(Ok(kind)) => Ok(kind == Attention::Global),
            _ => Err(Error::Msg(format!(
                "no packed Glimmer slot at layer {layer}"
            ))),
        }
    }

    /// K after QK normalization, V directly from the V projection. The
    /// incoming rows are already quantized when read by the first query.
    pub fn append_glimmer_global(
        &mut self,
        layer: usize,
        normalized_k: &Tensor,
        projected_v: &Tensor,
    ) -> Result<GlimmerPackedKv<'_>> {
        if !self.glimmer_global(layer)? {
            return Err(Error::Msg("Glimmer local layers require BF16 KV".into()));
        }
        self.check_glimmer_write(layer, None, normalized_k, projected_v)?;
        let (codes, metadata) = match self.glimmer_packed_tier() {
            Some(Tier::Int4) => pack_int4(normalized_k, projected_v)?,
            Some(Tier::Nvfp4) => pack_nvfp4(normalized_k, projected_v)?,
            _ => return Err(Error::Msg("missing Glimmer packed format".into())),
        };
        Ok(GlimmerPackedKv {
            stored: self.append_stored(layer, &codes, &metadata)?,
            cache: std::marker::PhantomData,
        })
    }
}

fn check_pair(k: &Tensor, v: &Tensor, ((kd, kt), (vd, vt)): Storage) -> Result<()> {
    let (batch, heads, tokens, dim) = k.dims4()?;
    if batch == 0
        || tokens == 0
        || heads != KV_HEADS
        || dim != kd
        || k.dtype() != kt
        || v.dims() != [batch, heads, tokens, vd]
        || v.dtype() != vt
        || !k.device().same_device(v.device())
    {
        return Err(Error::Msg("invalid Glimmer KV operands".into()));
    }
    Ok(())
}

fn pack_nvfp4(k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
    let (b, h, n, _) = k.dims4()?;
    let tile = |start, count| -> Result<(Tensor, Tensor)> {
        let x = Tensor::cat(&[k.narrow(2, start, count)?, v.narrow(2, start, count)?], 3)?;
        let (codes, scales) = nvfp4_kv::pack(&x.reshape(((), NVFP4_BLOCK))?)?;
        Ok((
            codes.reshape((b, h, count, HEAD_DIM))?,
            scales.reshape((b, h, count, NVFP4_METADATA))?,
        ))
    };
    if n <= KV_TILE {
        return tile(0, n);
    }
    // Stage only packed output for large appends and commit once, after
    // the last tile succeeds. No partially appended prefix on failure.
    let codes = Tensor::zeros((b, h, n, HEAD_DIM), DType::U8, k.device())?;
    let scales = Tensor::zeros((b, h, n, NVFP4_METADATA), DType::U8, k.device())?;
    for start in (0..n).step_by(KV_TILE) {
        let (c, s) = tile(start, (n - start).min(KV_TILE))?;
        codes.slice_set(&c, 2, start)?;
        scales.slice_set(&s, 2, start)?;
    }
    Ok((codes, scales))
}

fn pack_int4(k: &Tensor, v: &Tensor) -> Result<(Tensor, Tensor)> {
    let (batch, heads, tokens, _) = k.dims4()?;
    let x = Tensor::cat(&[k, v], 3)?
        .reshape(((), KV_GROUP))?
        .to_dtype(DType::F32)?;
    let low = x.min_keepdim(1)?;
    let high = x.max_keepdim(1)?;
    let delta = (&high - &low)?;
    let span = delta.gt(0f32)?.where_cond(&delta, &high.abs()?)?;
    // Round twice to binary16 *before* selecting codes. Keep the division
    // in FP32, including subnormal binary16 scales and fractional offsets.
    let scale = span
        .broadcast_div(&Tensor::new(15f32, x.device())?)?
        .maximum(MIN_SCALE)?
        .to_dtype(DType::F16)?;
    let s = scale.to_dtype(DType::F32)?;
    let offset = (&low / &s)?.to_dtype(DType::F16)?;
    let ratios = x
        .broadcast_div(&s)?
        .broadcast_sub(&offset.to_dtype(DType::F32)?)?;
    let q = round_ties_even(&ratios)?
        .clamp(0f32, 15f32)?
        .reshape(((), 2))?;
    let codes = (q.narrow(1, 0, 1)? + (q.narrow(1, 1, 1)? * 16.)?)?.to_dtype(DType::U8)?;
    let codes = codes.reshape((batch, heads, tokens, HEAD_DIM))?;
    let metadata =
        Tensor::cat(&[scale, offset], 1)?.reshape((batch, heads, tokens, KV_METADATA))?;
    #[cfg(all(test, feature = "model-inference-proof"))]
    crate::models::llama::glimmer_components::record_q4_pack(k, v, &codes, &metadata);
    Ok((codes, metadata))
}

/// Live global rows borrowed until the next cache mutation. Attending
/// over a long context only requires one decoded tile at a time.
pub struct GlimmerPackedKv<'a> {
    /// The four-bit codes and their scales, `[batch, heads, rows, bytes or parameters]`. A global
    /// layer keeps every position, so its rows never wrap.
    stored: StoredKv,
    cache: std::marker::PhantomData<&'a StepKvCache>,
}

/// Keys that a prompt's attention decodes and scores at once. Up to 256 queries of 32 heads
/// score them within the workspace of a local layer's window, which is slightly wider.
pub(crate) const PROMPT_KV_TILE: usize = 2048;

impl GlimmerPackedKv<'_> {
    pub fn positions(&self) -> usize {
        self.stored.held.len
    }

    /// The codes as keys and their scales as values.
    pub(crate) fn stored(&self) -> &StoredKv {
        &self.stored
    }

    /// Absolute token range. Narrow before flattening any strided buffer.
    pub fn decode_tile(&self, rows: Range<usize>) -> Result<(Tensor, Tensor)> {
        if rows.is_empty() || rows.end > self.positions() || rows.len() > PROMPT_KV_TILE {
            return Err(Error::Msg("invalid Glimmer global KV tile".into()));
        }
        #[cfg(all(test, feature = "model-inference-proof"))]
        let _phase = crate::glimmer_phases::scope(crate::glimmer_phases::Phase::KvTiles);
        let StoredKv { keys, values, held } = &self.stored;
        let (batch, heads, _, _) = keys.dims4()?;
        let codes = keys.narrow(2, held.at + rows.start, rows.len())?;
        let meta = values.narrow(2, held.at + rows.start, rows.len())?;
        let kv = match meta.dtype() {
            DType::F16 => {
                let codes = codes.reshape(((), KV_GROUP / 2))?;
                let meta = meta.reshape(((), 2))?;
                decode_fractional(&codes, &meta.narrow(1, 0, 1)?, &meta.narrow(1, 1, 1)?)?
            }
            DType::U8 => nvfp4_kv::decode(
                &codes.reshape(((), NVFP4_BLOCK / 2))?,
                &meta.reshape(((), 1))?,
            )?,
            _ => return Err(Error::Msg("invalid Glimmer KV metadata".into())),
        }
        .reshape((batch, heads, rows.len(), 2 * HEAD_DIM))?;
        Ok((
            kv.narrow(3, 0, HEAD_DIM)?,
            kv.narrow(3, HEAD_DIM, HEAD_DIM)?,
        ))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use crate::decode::PrefixSnapshot;
    use crate::primitives::{DecodeCache, KvCache, LayerKvShape};
    use candle_core::Device;

    pub(crate) fn fixture() -> (Config, KvLayout) {
        let mut json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        json["quantization_config"] = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/int4_quant.json"
        ))
        .unwrap();
        let config = Config::parse(&json).unwrap();
        let layout = KvLayout {
            dtype: DType::BF16,
            layers: (0..52)
                .map(|i| {
                    Some(LayerKvShape {
                        device: Device::Cpu,
                        kv_heads: 2,
                        key_dim: 128,
                        value_dim: 128,
                        retention: (i % 4 != 3).then_some((2048, 256)),
                    })
                })
                .collect(),
        };
        (config, layout)
    }

    pub(crate) fn nvfp4_config() -> Config {
        let mut json: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/config.json"
        ))
        .unwrap();
        let mut spec: serde_json::Value = serde_json::from_str(include_str!(
            "../../../../../contracts/core-llm/src/glimmer/nvfp4_quant.json"
        ))
        .unwrap();
        assert_eq!(
            spec.get("kv_cache_quant_algo"),
            Some(&serde_json::Value::Null)
        );
        let layers = spec["quantized_layers"].as_object_mut().unwrap();
        for (pattern, value) in std::mem::take(layers) {
            let count = if !pattern.contains("{}") {
                1
            } else if pattern.starts_with("model.language_model.") {
                52
            } else {
                50
            };
            for i in 0..count {
                layers.insert(pattern.replace("{}", &i.to_string()), value.clone());
            }
        }
        json["quantization_config"] = spec;
        Config::parse(&json).unwrap()
    }

    #[test]
    fn nvfp4_requires_explicit_supported_opt_in_and_charges_raw_bytes() -> Result<()> {
        let (int4, mut layout) = fixture();
        let nv = nvfp4_config();
        let dense = StepKvCache::preallocated(&layout, 3)?;
        assert_eq!(dense.glimmer_packed_tier(), None);
        assert_eq!(dense.memory().live_bytes, 52 * 3 * 1024);
        assert_eq!(dense.layer_kv(3)?.unwrap().0.dtype(), DType::BF16);
        assert_eq!(
            layout.glimmer_nvfp4_static_bytes(nv, 2, 5000)?,
            2 * (39 * 2303 * 1024 + 13 * 5000 * 288)
        );
        assert!(layout.glimmer_nvfp4_static_bytes(int4, 1, 3).is_err());
        assert!(StepKvCache::glimmer_int4_growing(nv, &layout).is_err());
        assert!(matches!(
            StepKvCache::glimmer_nvfp4_growing(nv, &layout),
            Err(Error::Unsupported(_))
        ));
        assert!(matches!(
            StepKvCache::glimmer_nvfp4_preallocated(nv, &layout, 1, 3),
            Err(Error::Unsupported(_))
        ));
        layout.layers[51].as_mut().unwrap().retention = Some((2048, 256));
        assert!(layout.glimmer_nvfp4_static_bytes(nv, 1, 3).is_err());
        Ok(())
    }

    #[test]
    fn nvfp4_prefix_isolation_rollback_and_retry_preserve_both_byte_buffers() -> Result<()> {
        let (int4, layout) = fixture();
        let cfg = nvfp4_config();
        // Raw storage only. No quantizer runs on CPU. The public NVFP4
        // constructors must refuse it, as tested above.
        let mut cache = StepKvCache::allocate(&layout, 2, 4, Some(cfg))?;
        assert_eq!(cache.memory().live_bytes, 2 * 4 * (39 * 1024 + 13 * 288));
        let codes = Tensor::full(0xf6u8, (2, 2, 2, 128), &Device::Cpu)?;
        let scales = Tensor::full(0x38u8, (2, 2, 2, 16), &Device::Cpu)?;
        let t = Tensor::zeros((2, 2, 2, 128), DType::BF16, &Device::Cpu)?;
        for i in 0..52 {
            if i % 4 == 3 {
                cache.restore_layer(i, 0, &codes, &scales)?;
            } else {
                cache.update(i, &t, &t)?;
            }
        }
        let prefix = cache.snapshot(2)?;
        assert!(cache.snapshot(1).is_err());
        let mut dense = StepKvCache::growing(&layout);
        let mut other = StepKvCache::glimmer_int4_growing(int4, &layout)?;
        for target in [&mut dense, &mut other] {
            assert!(target.restore(&prefix, 2).is_err());
            assert_eq!(target.offset(), 0);
        }
        let mut growing = StepKvCache::growing(&layout);
        growing.glimmer_packed = Some(Format::new(cfg, &layout));
        let mut malformed = prefix.clone();
        if let crate::decode::PrefixEntry::Kv { layers, .. } = &mut malformed {
            layers[51] = Some((codes.clone(), scales.to_dtype(DType::F16)?));
        }
        assert!(growing.restore(&malformed, 2).is_err());
        assert!(growing.restore(&prefix, 1).is_err());
        assert_eq!(growing.offset(), 0);
        growing.restore(&prefix, 2)?;
        assert_eq!(growing.memory().live_bytes, 2 * 2 * (39 * 1024 + 13 * 288));
        for c in [&mut cache, &mut growing] {
            assert_eq!(c.glimmer_packed_tier(), Some(Tier::Nvfp4));
            assert!(!c.is_glimmer_int4());
            c.rollback_to(1)?;
            assert!(c.update(3, &t, &t).is_err());
            assert!(c.append_glimmer_global(3, &t, &t).is_err());
            assert_eq!(c.layer_kv(3)?.unwrap().0.dim(2)?, 1);
            let new_codes = Tensor::full(0x21u8, (2, 2, 1, 128), &Device::Cpu)?;
            let new_scales = Tensor::full(0x40u8, (2, 2, 1, 16), &Device::Cpu)?;
            c.append_storage(3, &new_codes, &new_scales)?;
            c.retain_sequences(&[1])?;
            let (k, v) = c.layer_kv(3)?.unwrap();
            for (data, width, old, new) in [(k, 128, 0xf6u8, 0x21u8), (v, 16, 0x38u8, 0x40u8)] {
                assert_eq!(data.dims(), &[1, 2, 2, width]);
                for head in data.flatten_all()?.to_vec1::<u8>()?.chunks_exact(width * 2) {
                    assert!(head[..width].iter().all(|&b| b == old));
                    assert!(head[width..].iter().all(|&b| b == new));
                }
            }
        }
        Ok(())
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap()
    }

    #[test]
    fn codes_metadata_and_first_read_follow_qat_spec() -> Result<()> {
        let (cfg, layout) = fixture();
        let mut cache = StepKvCache::glimmer_int4_preallocated(cfg, &layout, 1, 4)?;
        let mut k = vec![0f32; 256];
        k[..8].copy_from_slice(&[0.5, 1.5, 2.5, 3.5, 14.5, 0., 15., 0.]);
        // FP16(-1/FP16(6/15)) is -2.5. Code 2 for zero, not 3.
        k[32..36].copy_from_slice(&[0., 5., -1., 0.]);
        k[64..96].fill(-15.);
        k[128..].fill(30.);
        let k = Tensor::from_vec(k, (1, 2, 1, 128), &Device::Cpu)?.to_dtype(DType::BF16)?;
        let v = Tensor::full(-45f32, (1, 2, 1, 128), &Device::Cpu)?.to_dtype(DType::BF16)?;
        assert!(cache.update(3, &k, &v).is_err());
        assert!(cache.append_glimmer_global(2, &k, &v).is_err());
        assert!(cache
            .append_glimmer_global(3, &k, &v.to_dtype(DType::F32)?)
            .is_err());
        let packed = cache.append_glimmer_global(3, &k, &v)?;
        assert_eq!(packed.positions(), 1);
        let codes = packed.stored.keys.flatten_all()?.to_vec1::<u8>()?;
        assert_eq!(&codes[..4], &[0x20, 0x42, 0x0e, 0x0f]);
        assert_eq!(&codes[16..18], &[0xf2, 0x20]);
        let metadata = host(&packed.stored.values);
        assert_eq!(
            &metadata[..8],
            &[
                1.,
                0.,
                half::f16::from_f32(0.4).to_f32(),
                -2.5,
                1.,
                -15.,
                MIN_SCALE,
                0.
            ]
        );
        let (keys, values) = packed.decode_tile(0..1)?;
        assert_eq!(keys.dtype(), DType::BF16);
        let keys = host(&keys);
        assert_eq!(&keys[..8], &[0., 2., 2., 4., 14., 0., 15., 0.]);
        assert_eq!(keys[32], half::bf16::from_f32(-0.2).to_f32());
        assert_eq!(&keys[64..96], &[-15.; 32]);
        assert_eq!(&keys[128..], &[30.; 128]);
        assert_eq!(host(&values), vec![-45.; 256]);
        assert!(packed.decode_tile(0..2).is_err());
        assert!(packed.decode_tile(1..1).is_err());
        Ok(())
    }

    #[test]
    fn a_decoded_tile_holds_at_most_the_keys_of_a_prompt_tile() -> Result<()> {
        let (cfg, layout) = fixture();
        let mut cache = StepKvCache::glimmer_int4_growing(cfg, &layout)?;
        let kv = Tensor::ones((1, 2, PROMPT_KV_TILE + 1, 128), DType::BF16, &Device::Cpu)?;
        let packed = cache.append_glimmer_global(3, &kv, &kv)?;
        let (keys, _) = packed.decode_tile(1..PROMPT_KV_TILE + 1)?;
        assert_eq!(keys.dims(), [1, 2, PROMPT_KV_TILE, 128]);
        assert!(packed.decode_tile(0..PROMPT_KV_TILE + 1).is_err());
        Ok(())
    }

    #[test]
    fn long_prefix_checks_target_batch_before_seeding_any_absolute_offset() -> Result<()> {
        let (cfg, layout) = fixture();
        let len = SLIDING_WINDOW + 256;
        let prefix = |batch| -> Result<crate::decode::PrefixEntry> {
            // Share storage across layers. Each local prefix has a nonzero
            // starting position after the first eviction from the ring.
            let local = Tensor::zeros(
                (batch, KV_HEADS, len - 1, HEAD_DIM),
                DType::BF16,
                &Device::Cpu,
            )?;
            let codes = Tensor::zeros((batch, KV_HEADS, len, HEAD_DIM), DType::U8, &Device::Cpu)?;
            let metadata = Tensor::ones(
                (batch, KV_HEADS, len, KV_METADATA),
                DType::F16,
                &Device::Cpu,
            )?;
            Ok(crate::decode::PrefixEntry::Kv {
                window_end: Some(len),
                layers: (0..NUM_LAYERS)
                    .map(|i| {
                        Some(if i % 4 == 3 {
                            (codes.clone(), metadata.clone())
                        } else {
                            (local.clone(), local.clone())
                        })
                    })
                    .collect(),
                block_draft: None,
            })
        };
        let mut target = StepKvCache::glimmer_int4_preallocated(cfg, &layout, 2, len)?;
        assert!(target.restore(&prefix(1)?, len).is_err());
        assert_eq!(target.offset(), 0);
        target.restore(&prefix(2)?, len)?;
        assert_eq!(target.offset(), len as i32);
        assert_eq!(
            target.layer_kv(51)?.unwrap().0.dims(),
            &[2, KV_HEADS, len, HEAD_DIM]
        );
        Ok(())
    }

    #[test]
    fn local_restore_and_append_stop_at_absolute_position_limit() -> Result<()> {
        let (cfg, layout) = fixture();
        let mut cache = StepKvCache::glimmer_int4_growing(cfg, &layout)?;
        let retained = SLIDING_WINDOW - 1;
        let tail = Tensor::zeros((1, KV_HEADS, retained, HEAD_DIM), DType::BF16, &Device::Cpu)?;
        let one = tail.narrow(2, 0, 1)?;
        let limit = MAX_POSITION_EMBEDDINGS;
        for first in [limit - retained + 1, usize::MAX] {
            assert!(cache.restore_layer(0, first, &tail, &tail).is_err());
            assert_eq!(cache.offset(), 0);
        }
        for layer in [0, 1] {
            cache.restore_layer(layer, limit - retained - 1, &tail, &tail)?;
            cache.update(layer, &one, &one)?;
            assert_eq!(cache.offset(), limit as i32);
            assert!(
                matches!(cache.update(layer,&one,&one),Err(Error::KvCapacityExceeded{requested,capacity}) if requested==limit+1 && capacity==limit)
            );
            assert_eq!(cache.offset(), limit as i32);
        }
        cache.rollback_to((limit - 1) as i32)?;
        cache.update(0, &one, &one)?;
        assert_eq!(cache.offset(), limit as i32);
        let mut bounded = StepKvCache::glimmer_int4_preallocated(cfg, &layout, 1, 1)?;
        assert!(bounded.restore_layer(0, 0, &tail, &tail).is_err());
        assert_eq!(bounded.offset(), 0);
        bounded.update(0, &one, &one)?;
        assert!(bounded.update(0, &one, &one).is_err());
        assert_eq!(bounded.offset(), 1);
        Ok(())
    }

    #[test]
    fn both_backings_preserve_prefix_rollback_compaction_and_retry() -> Result<()> {
        let (cfg, mut layout) = fixture();
        let mut cache = StepKvCache::glimmer_int4_preallocated(cfg, &layout, 2, 4)?;
        assert_eq!(cache.memory().live_bytes, 2 * 4 * (39 * 1024 + 13 * 320));
        assert_eq!(
            layout.glimmer_int4_static_bytes(cfg, 1, 5000)?,
            39 * 2303 * 1024 + 13 * 5000 * 320
        );
        let tile = |values: &[f32]| -> Result<Tensor> {
            Ok(
                Tensor::from_slice(values, (values.len(), 1, 1, 1), &Device::Cpu)?
                    .to_dtype(DType::BF16)?
                    .broadcast_as((values.len(), 2, 1, 128))?
                    .contiguous()?,
            )
        };
        let write = |c: &mut StepKvCache, t: &Tensor| -> Result<()> {
            for layer in 0..52 {
                if layer % 4 == 3 {
                    c.append_glimmer_global(layer, t, t)?;
                } else {
                    c.update(layer, t, t)?;
                }
            }
            Ok(())
        };
        write(&mut cache, &tile(&[15., 30.])?)?;
        cache.retain_sequences(&[1])?;
        let prefix = cache.snapshot(1)?;
        assert!(cache.snapshot(0).is_err());
        let mut growing = StepKvCache::glimmer_int4_growing(cfg, &layout)?;
        growing.restore(&prefix, 1)?;
        assert_eq!(growing.memory().live_bytes, 39 * 1024 + 13 * 320);
        let mut dense = StepKvCache::growing(&layout);
        assert!(dense.restore(&prefix, 1).is_err());
        assert_eq!(dense.offset(), 0);
        let mut fresh = StepKvCache::glimmer_int4_growing(cfg, &layout)?;
        let mut invalid = prefix.clone();
        if let crate::decode::PrefixEntry::Kv { layers, .. } = &mut invalid {
            layers[51] = layers[0].clone();
        }
        assert!(fresh.restore(&invalid, 1).is_err());
        assert_eq!(fresh.offset(), 0);
        fresh.restore(&prefix, 1)?;
        assert_eq!(fresh.offset(), 1);
        for c in [&mut cache, &mut growing] {
            write(c, &tile(&[-15.])?)?;
            c.rollback_to(1)?;
            write(c, &tile(&[45.])?)?;
            assert_eq!(c.offset(), 2);
            let local = c.layer_kv(0)?.unwrap().0;
            assert_eq!(local.dtype(), DType::BF16);
            let t = tile(&[60.])?;
            let packed = c.append_glimmer_global(3, &t, &t)?;
            assert_eq!(packed.positions(), 3);
            let (k, v) = packed.decode_tile(0..3)?;
            for x in [k, v] {
                let data = host(&x);
                assert_eq!([data[0], data[128], data[256]], [30., 45., 60.]);
            }
            c.rollback_to(2)?;
        }
        let big = Tensor::zeros((1, 2, 3, 128), DType::BF16, &Device::Cpu)?;
        assert!(cache.append_glimmer_global(3, &big, &big).is_err());
        let t = tile(&[75.])?;
        assert_eq!(cache.append_glimmer_global(3, &t, &t)?.positions(), 3);
        layout.layers[3].as_mut().unwrap().retention = Some((2048, 256));
        assert!(StepKvCache::glimmer_int4_growing(cfg, &layout).is_err());
        Ok(())
    }

    /// The attention as it was before a tile was shared: every part of at most
    /// `chunk` rows decodes its own tiles.
    fn attend_decoding_per_part(
        q: &Tensor,
        keys: usize,
        scale: f64,
        mask: Option<&Tensor>,
        chunk: usize,
        decode: &dyn Fn(Range<usize>) -> Result<(Tensor, Tensor)>,
    ) -> Result<Tensor> {
        use candle_layers::attention::MASK_NEG;
        let (b, h, rows, d) = q.dims4()?;
        let groups = h / KV_HEADS;
        let mut output = Vec::new();
        for start in (0..rows).step_by(chunk) {
            let n = chunk.min(rows - start);
            let query =
                q.narrow(2, start, n)?
                    .contiguous()?
                    .reshape((b, KV_HEADS, groups * n, d))?;
            let first = keys - rows + start;
            let end = if mask.is_some() { keys } else { first + n };
            let mut running: Option<(Tensor, Tensor, Tensor)> = None;
            for left in (0..end).step_by(KV_TILE) {
                let count = KV_TILE.min(end - left);
                let (k, v) = decode(left..left + count)?;
                let kt = k.contiguous()?.to_dtype(DType::F32)?.transpose(2, 3)?;
                let mut scores = (query.matmul(&kt)? * scale)?;
                let tile = match mask {
                    Some(m) => Some(m.narrow(3, left, count)?.narrow(2, start, n)?),
                    None if left + count > first + 1 => {
                        let data = (0..n * count)
                            .map(|i| {
                                if left + i % count > first + i / count {
                                    MASK_NEG
                                } else {
                                    0.
                                }
                            })
                            .collect::<Vec<_>>();
                        Some(Tensor::from_vec(data, (1, 1, n, count), q.device())?)
                    }
                    None => None,
                };
                if let Some(tile) = tile {
                    scores = scores
                        .reshape((b, KV_HEADS, groups, n, count))?
                        .broadcast_add(&tile.unsqueeze(2)?)?
                        .reshape((b, KV_HEADS, groups * n, count))?;
                }
                let mut peak = scores.max_keepdim(3)?.maximum(MASK_NEG)?;
                if let Some((previous, _, _)) = &running {
                    peak = peak.maximum(previous)?;
                }
                let weights = scores.broadcast_sub(&peak)?.exp()?;
                let mut mass = weights.sum_keepdim(3)?;
                let mut sum = weights.matmul(&v.contiguous()?.to_dtype(DType::F32)?)?;
                if let Some((previous, denom, values)) = running {
                    let adjust = (&previous - &peak)?.exp()?;
                    mass = (mass + (denom * &adjust)?)?;
                    sum = (sum + values.broadcast_mul(&adjust)?)?;
                }
                running = Some((peak, mass, sum));
            }
            let (_, mass, sum) = running.unwrap();
            output.push(sum.broadcast_div(&mass)?.reshape((b, h, n, d))?);
        }
        Ok(Tensor::cat(&output, 2)?)
    }

    #[test]
    fn a_block_decodes_each_tile_once_and_keeps_the_bits_of_every_part() -> Result<()> {
        use crate::primitives::sampler::{SplitMix64, TokenRng};
        use candle_layers::attention::{AttentionOp, AttnMask, MASK_NEG};
        use candle_quant_kernels::{e4m3_to_f32, E2M1_LUT};
        let mut rng = SplitMix64::new(7689);
        let mut random = |shape: (usize, usize, usize, usize), size: f32| {
            let n = shape.0 * shape.1 * shape.2 * shape.3;
            let data = (0..n)
                .map(|_| (rng.next_f32() - 0.5) * size)
                .collect::<Vec<_>>();
            Tensor::from_vec(data, shape, &Device::Cpu)
        };
        const KEYS: usize = 530;
        let (cfg, layout) = fixture();
        let mut cache = StepKvCache::glimmer_int4_growing(cfg, &layout)?;
        let k = random((2, 2, KEYS, 128), 2.)?.to_dtype(DType::BF16)?;
        let v = random((2, 2, KEYS, 128), 8.)?.to_dtype(DType::BF16)?;
        let int4 = cache.append_glimmer_global(3, &k, &v)?;
        // The NVFP4 decoder needs CUDA. This is its table on the host, over
        // the same bytes a tile of the cache holds.
        let mut bytes = |width, low: f64, span: f64| -> Result<Tensor> {
            Ok(random((2, 2, KEYS, width), 1.)?
                .affine(span, low + span / 2.)?
                .to_dtype(DType::U8)?)
        };
        let codes = bytes(HEAD_DIM, 0., 255.)?;
        let scales = bytes(NVFP4_METADATA, 40., 16.)?;
        let nvfp4 = |rows: Range<usize>| -> Result<(Tensor, Tensor)> {
            let part = |t: &Tensor| {
                t.narrow(2, rows.start, rows.len())?
                    .flatten_all()?
                    .to_vec1()
            };
            let (codes, scales): (Vec<u8>, Vec<u8>) = (part(&codes)?, part(&scales)?);
            let data = codes
                .iter()
                .enumerate()
                .flat_map(|(i, code)| {
                    let scale = e4m3_to_f32(scales[2 * i / NVFP4_BLOCK]);
                    [code & 15, code >> 4].map(|c| E2M1_LUT[c as usize] * scale)
                })
                .collect::<Vec<_>>();
            let kv = Tensor::from_vec(data, (2, 2, rows.len(), 2 * HEAD_DIM), &Device::Cpu)?
                .to_dtype(DType::BF16)?;
            Ok((
                kv.narrow(3, 0, HEAD_DIM)?,
                kv.narrow(3, HEAD_DIM, HEAD_DIM)?,
            ))
        };
        let int4 = |rows: Range<usize>| int4.decode_tile(rows);
        let bits = |t: &Tensor| -> Result<Vec<u32>> {
            let data = t.flatten_all()?.to_vec1::<f32>()?;
            assert!(data.iter().all(|x| x.is_finite()));
            Ok(data.into_iter().map(f32::to_bits).collect())
        };
        let scale = 128f64.powf(-0.5);
        for decode in [
            &int4 as &dyn Fn(Range<usize>) -> Result<(Tensor, Tensor)>,
            &nvfp4,
        ] {
            let attend = |q: &Tensor, keys, mask: AttnMask<'_>, rows| -> Result<Tensor> {
                let mut tiles = Vec::new();
                let out = AttentionOp::attend_llm_gqa_tiled(
                    q,
                    KV_HEADS,
                    keys,
                    scale as f32,
                    mask,
                    (rows, KV_TILE),
                    |tile| {
                        tiles.push(tile.clone());
                        decode(tile).map_err(|e| candle_core::Error::msg(e).into())
                    },
                )?;
                let once = (0..keys)
                    .step_by(KV_TILE)
                    .map(|left| left..keys.min(left + KV_TILE))
                    .collect::<Vec<_>>();
                assert_eq!(tiles, once, "{} rows over {keys} keys", q.dim(2)?);
                Ok(out)
            };
            // Verified blocks: one-row products, each over its own prefix, on
            // every side of a tile boundary.
            for rows in [1, 2, 5, 16] {
                let q = random((2, 4, rows, 128), 2.)?;
                for keys in [rows, 255, 256, 257, 258, 511, 512, 513, 520, KEYS] {
                    let ordinary = (0..rows)
                        .map(|row| {
                            let one = q.narrow(2, row, 1)?.contiguous()?;
                            attend_decoding_per_part(
                                &one,
                                keys - rows + row + 1,
                                scale,
                                None,
                                1,
                                decode,
                            )
                        })
                        .collect::<Result<Vec<_>>>()?;
                    assert_eq!(
                        bits(&attend(&q, keys, AttnMask::Causal, 1)?)?,
                        bits(&Tensor::cat(&ordinary, 2)?)?,
                        "{rows} verified rows over {keys} keys"
                    );
                }
            }
            // Prefill blocks, causal and with leading pads in one lane.
            for (rows, keys, chunk) in [(256, 256, 256), (256, 513, 256), (40, KEYS, 7)] {
                let q = random((2, 4, rows, 128), 2.)?;
                let pads = [0, keys - rows];
                let data = (0..2 * rows * keys)
                    .map(|i| {
                        let (lane, row, key) = (i / (rows * keys), i / keys % rows, i % keys);
                        let position = keys - rows + row;
                        if key > position || key < pads[lane] {
                            MASK_NEG
                        } else {
                            0.
                        }
                    })
                    .collect::<Vec<_>>();
                let padded = Tensor::from_vec(data, (2, 1, rows, keys), &Device::Cpu)?;
                for (live, mask) in [
                    (AttnMask::Causal, None),
                    (AttnMask::Additive(&padded), Some(&padded)),
                ] {
                    assert_eq!(
                        bits(&attend(&q, keys, live, chunk)?)?,
                        bits(&attend_decoding_per_part(
                            &q, keys, scale, mask, chunk, decode
                        )?)?,
                        "{rows} prefill rows over {keys} keys, padded: {}",
                        mask.is_some()
                    );
                }
            }
        }
        Ok(())
    }
}
