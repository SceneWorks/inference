//! The SheetSage2 BART decoder (transformers 4.45.2 `BartDecoder` as configured by
//! `modeling_sheetsage2.py`): token embeddings (scale 1.0) tied to the output projection, learned
//! positions with BART's offset of 2, `layernorm_embedding`, post-LN layers with biased
//! self-attention (causal), cross-attention over the encoder memory, and a GELU FFN.
//!
//! Decoding is incremental: the self-attention K/V are written in place into a preallocated
//! [`StaticKvCache`] (zero per-token `Tensor::cat` reallocations, OPT-21 / SW-7448) and attended
//! via zero-copy [`sdpa_gqa`], while the cross-attention K/V are projected from the memory
//! **once** per window.

use candle_audio::candle_core::{DType, Device, Tensor};
use candle_llm::primitives::{sdpa_gqa, AttnMask, KvCache, StaticKvCache};

use super::config::SheetSage2Config;
use super::mert::{LayerNorm, Linear};
use super::weights::Weights;
use crate::Error;

const OFFSET: usize = 2;

fn map_llm_err(err: candle_llm::Error) -> Error {
    match err {
        candle_llm::Error::Candle(e) => Error::Candle(e),
        candle_llm::Error::Canceled => Error::Canceled,
        e @ candle_llm::Error::KvCapacityExceeded { .. } => Error::Request(e.to_string()),
        other => Error::Decode(other.to_string()),
    }
}

#[derive(Clone, Debug)]
struct Attention {
    q: Linear,
    k: Linear,
    v: Linear,
    out: Linear,
}

#[derive(Clone, Debug)]
struct Layer {
    self_attn: Attention,
    self_norm: LayerNorm,
    cross_attn: Attention,
    cross_norm: LayerNorm,
    fc1: Linear,
    fc2: Linear,
    final_norm: LayerNorm,
}

/// The decoder weights.
#[derive(Clone, Debug)]
pub struct Decoder {
    embedding: Tensor,
    embedding_t: Tensor,
    positions: Tensor,
    norm_embedding: LayerNorm,
    layers: Vec<Layer>,
    heads: usize,
    width: usize,
    bytes: usize,
}

/// Per-window decoding state: cached cross-attention K/V and preallocated self-attention
/// [`StaticKvCache`].
pub struct DecoderCache {
    cross: Vec<(Tensor, Tensor)>,
    self_kv: StaticKvCache,
    length: usize,
}

impl DecoderCache {
    /// Tokens decoded so far.
    pub fn len(&self) -> usize {
        self.length
    }

    /// Whether nothing was decoded yet.
    pub fn is_empty(&self) -> bool {
        self.length == 0
    }

    /// Positional capacity preallocated in the self-attention [`StaticKvCache`].
    pub fn capacity(&self) -> usize {
        self.self_kv.capacity()
    }

    /// Device bytes held by the preallocated self-attention [`StaticKvCache`].
    pub fn self_kv_bytes(&self) -> usize {
        self.self_kv.bytes()
    }

    /// Storage addresses of `layer`'s `(keys, values)` buffers in the self-attention
    /// [`StaticKvCache`], stable for the lifetime of the cache.
    pub fn self_kv_storage_addresses(&self, layer: usize) -> Result<(usize, usize), Error> {
        self.self_kv.storage_addresses(layer).map_err(map_llm_err)
    }
}

/// Reference growing-concat decoder cache (`Tensor::cat` per token) kept under `#[cfg(test)]` so
/// parity proofs directly verify [`StaticKvCache`] matches `Tensor::cat` decoding step-for-step.
#[cfg(test)]
pub(crate) struct CatDecoderCache {
    cross: Vec<(Tensor, Tensor)>,
    selfs: Vec<Option<(Tensor, Tensor)>>,
    length: usize,
}

impl Decoder {
    /// Load from SheetSage2's `token_embedding.weight` and `decoder.*` for `config`'s shape.
    pub(crate) fn load(
        w: &mut Weights,
        config: &SheetSage2Config,
        device: &Device,
    ) -> Result<Self, Error> {
        let (vocab, width, layers, heads, ffn, max_positions) = (
            config.vocab_size,
            config.hidden_size,
            config.decoder_layers,
            config.num_attention_heads,
            config.intermediate_size,
            config.max_output_seq_len,
        );
        let embedding = w.take("token_embedding.weight", &[vocab, width])?;
        let positions = w.take(
            "decoder.embed_positions.weight",
            &[max_positions + OFFSET, width],
        )?;
        let norm_embedding =
            LayerNorm::take(w, "decoder.layernorm_embedding", width, 1e-5, device)?;
        let mut bytes = (embedding.elem_count() + positions.elem_count()) * 4 + 2 * width * 4;
        let mut out = Vec::new();
        for i in 0..layers {
            let p = format!("decoder.layers.{i}");
            let mut lin = |name: &str, o: usize, inp: usize| -> Result<Linear, Error> {
                let l = Linear::new(
                    &w.take(&format!("{p}.{name}.weight"), &[o, inp])?,
                    Some(w.take(&format!("{p}.{name}.bias"), &[o])?),
                    device,
                )?;
                bytes += l.bytes();
                Ok(l)
            };
            let self_attn = Attention {
                q: lin("self_attn.q_proj", width, width)?,
                k: lin("self_attn.k_proj", width, width)?,
                v: lin("self_attn.v_proj", width, width)?,
                out: lin("self_attn.out_proj", width, width)?,
            };
            let cross_attn = Attention {
                q: lin("encoder_attn.q_proj", width, width)?,
                k: lin("encoder_attn.k_proj", width, width)?,
                v: lin("encoder_attn.v_proj", width, width)?,
                out: lin("encoder_attn.out_proj", width, width)?,
            };
            let fc1 = lin("fc1", ffn, width)?;
            let fc2 = lin("fc2", width, ffn)?;
            out.push(Layer {
                self_attn,
                self_norm: LayerNorm::take(
                    w,
                    &format!("{p}.self_attn_layer_norm"),
                    width,
                    1e-5,
                    device,
                )?,
                cross_attn,
                cross_norm: LayerNorm::take(
                    w,
                    &format!("{p}.encoder_attn_layer_norm"),
                    width,
                    1e-5,
                    device,
                )?,
                fc1,
                fc2,
                final_norm: LayerNorm::take(
                    w,
                    &format!("{p}.final_layer_norm"),
                    width,
                    1e-5,
                    device,
                )?,
            });
            bytes += 6 * width * 4;
        }
        let embedding = embedding.to_device(device)?;
        Ok(Self {
            embedding_t: embedding.t()?.contiguous()?,
            embedding,
            positions: positions.to_device(device)?,
            norm_embedding,
            layers: out,
            heads,
            width,
            bytes,
        })
    }

    /// Parameter bytes on the device.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Positional capacity.
    pub fn max_positions(&self) -> usize {
        self.positions.dim(0).unwrap_or(OFFSET) - OFFSET
    }

    /// Bytes required to preallocate a self-attention [`StaticKvCache`] for `capacity` tokens.
    pub fn static_kv_cache_bytes(&self, capacity: usize) -> usize {
        StaticKvCache::buffer_bytes(
            self.layers.len(),
            1,
            self.heads,
            self.width / self.heads,
            capacity,
            DType::F32,
        )
    }

    /// Bytes required to cache cross-attention K/V for one encoder window of `frames` frames.
    pub fn cross_kv_cache_bytes(&self, frames: usize) -> usize {
        StaticKvCache::buffer_bytes(
            self.layers.len(),
            1,
            self.heads,
            self.width / self.heads,
            frames,
            DType::F32,
        )
    }

    fn split_heads(&self, x: &Tensor) -> Result<Tensor, Error> {
        let (b, t, _) = x.dims3()?;
        Ok(x.reshape((b, t, self.heads, self.width / self.heads))?
            .transpose(1, 2)?
            .contiguous()?)
    }

    fn project_cross(&self, memory: &Tensor) -> Result<Vec<(Tensor, Tensor)>, Error> {
        self.layers
            .iter()
            .map(|l| {
                Ok((
                    self.split_heads(&l.cross_attn.k.forward(memory)?)?,
                    self.split_heads(&l.cross_attn.v.forward(memory)?)?,
                ))
            })
            .collect()
    }

    /// Project `memory` (`[1, frames, width]`) into every layer's cross-attention K/V and
    /// preallocate the self-attention [`StaticKvCache`] up to [`Self::max_positions`].
    pub fn start(&self, memory: &Tensor) -> Result<DecoderCache, Error> {
        self.start_with_capacity(memory, self.max_positions())
    }

    /// Project `memory` (`[1, frames, width]`) into every layer's cross-attention K/V and
    /// preallocate the self-attention [`StaticKvCache`] sized to `capacity` tokens
    /// (`1..=self.max_positions()`).
    pub fn start_with_capacity(
        &self,
        memory: &Tensor,
        capacity: usize,
    ) -> Result<DecoderCache, Error> {
        if capacity == 0 || capacity > self.max_positions() {
            return Err(Error::Request(format!(
                "decoder static KV capacity {capacity} must be in 1..={}",
                self.max_positions()
            )));
        }
        let self_kv = StaticKvCache::new(
            self.layers.len(),
            1,
            self.heads,
            self.width / self.heads,
            capacity,
            DType::F32,
            self.embedding.device(),
        )
        .map_err(map_llm_err)?;
        let cross = self.project_cross(memory)?;
        Ok(DecoderCache {
            cross,
            self_kv,
            length: 0,
        })
    }

    fn attend(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: AttnMask<'_>,
    ) -> Result<Tensor, Error> {
        let head_dim = self.width / self.heads;
        let scale = 1.0 / (head_dim as f32).sqrt();
        let out = sdpa_gqa(q, k, v, scale, mask).map_err(map_llm_err)?;
        let (b, h, t, d) = out.dims4()?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape((b, t, h * d))?)
    }

    /// Feed `tokens` (the whole prefix on the first call, then one token) and return the logits of
    /// the last position, `[vocab]`.
    pub fn step(&self, cache: &mut DecoderCache, tokens: &[u32]) -> Result<Tensor, Error> {
        let device = self.embedding.device();
        let n = tokens.len();
        if n == 0 {
            return Err(Error::Request(
                "decoder step requires at least one token".into(),
            ));
        }
        let past = cache.length;
        if past + n > self.max_positions() {
            return Err(Error::Request(format!(
                "decoder context of {} positions exceeded",
                self.max_positions()
            )));
        }
        if past + n > cache.capacity() {
            return Err(Error::Request(format!(
                "decoder static KV cache capacity of {} positions exceeded (requested {})",
                cache.capacity(),
                past + n
            )));
        }
        let ids = Tensor::from_vec(tokens.to_vec(), n, device)?;
        let embeds = self.embedding.index_select(&ids, 0)?;
        let positions = self.positions.narrow(0, past + OFFSET, n)?;
        let mut h = self
            .norm_embedding
            .forward(&(embeds + positions)?.unsqueeze(0)?)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let residual = h.clone();
            let q = self.split_heads(&layer.self_attn.q.forward(&h)?)?;
            let k_new = self.split_heads(&layer.self_attn.k.forward(&h)?)?;
            let v_new = self.split_heads(&layer.self_attn.v.forward(&h)?)?;
            let (k, v) = cache
                .self_kv
                .update(index, &k_new, &v_new)
                .map_err(map_llm_err)?;
            let attended = self.attend(&q, &k, &v, AttnMask::Causal)?;
            h = layer
                .self_norm
                .forward(&(residual + layer.self_attn.out.forward(&attended)?)?)?;
            let residual = h.clone();
            let q = self.split_heads(&layer.cross_attn.q.forward(&h)?)?;
            let (ck, cv) = &cache.cross[index];
            let attended = self.attend(&q, ck, cv, AttnMask::None)?;
            h = layer
                .cross_norm
                .forward(&(residual + layer.cross_attn.out.forward(&attended)?)?)?;
            let residual = h.clone();
            let ffn = layer.fc2.forward(&layer.fc1.forward(&h)?.gelu_erf()?)?;
            h = layer.final_norm.forward(&(residual + ffn)?)?;
        }
        cache.length += n;
        let last = h.narrow(1, n - 1, 1)?.reshape((1, self.width))?;
        Ok(last.matmul(&self.embedding_t)?.flatten_all()?)
    }

    #[cfg(test)]
    pub(crate) fn start_cat(&self, memory: &Tensor) -> Result<CatDecoderCache, Error> {
        let cross = self.project_cross(memory)?;
        Ok(CatDecoderCache {
            cross,
            selfs: vec![None; self.layers.len()],
            length: 0,
        })
    }

    #[cfg(test)]
    fn attend_cat(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        causal_offset: Option<usize>,
    ) -> Result<Tensor, Error> {
        let head_dim = self.width / self.heads;
        let scale = 1.0 / (head_dim as f64).sqrt();
        let mut scores = (q.matmul(&k.transpose(2, 3)?.contiguous()?)? * scale)?;
        if let Some(offset) = causal_offset {
            let (tq, tk) = (scores.dim(2)?, scores.dim(3)?);
            if tq > 1 {
                let mask: Vec<f32> = (0..tq)
                    .flat_map(|i| {
                        (0..tk).map(move |j| {
                            if j > offset + i {
                                f32::NEG_INFINITY
                            } else {
                                0.0
                            }
                        })
                    })
                    .collect();
                let mask = Tensor::from_vec(mask, (1, 1, tq, tk), scores.device())?;
                scores = scores.broadcast_add(&mask)?;
            }
        }
        let probs = candle_nn::ops::softmax_last_dim(&scores)?;
        let out = probs.matmul(v)?;
        let (b, h, t, d) = out.dims4()?;
        Ok(out.transpose(1, 2)?.contiguous()?.reshape((b, t, h * d))?)
    }

    #[cfg(test)]
    pub(crate) fn step_cat(
        &self,
        cache: &mut CatDecoderCache,
        tokens: &[u32],
    ) -> Result<Tensor, Error> {
        let device = self.embedding.device();
        let n = tokens.len();
        let past = cache.length;
        if past + n > self.max_positions() {
            return Err(Error::Request(format!(
                "decoder context of {} positions exceeded",
                self.max_positions()
            )));
        }
        let ids = Tensor::from_vec(tokens.to_vec(), n, device)?;
        let embeds = self.embedding.index_select(&ids, 0)?;
        let positions = self.positions.narrow(0, past + OFFSET, n)?;
        let mut h = self
            .norm_embedding
            .forward(&(embeds + positions)?.unsqueeze(0)?)?;
        for (index, layer) in self.layers.iter().enumerate() {
            let residual = h.clone();
            let q = self.split_heads(&layer.self_attn.q.forward(&h)?)?;
            let k_new = self.split_heads(&layer.self_attn.k.forward(&h)?)?;
            let v_new = self.split_heads(&layer.self_attn.v.forward(&h)?)?;
            let (k, v) = match cache.selfs[index].take() {
                Some((k, v)) => (
                    Tensor::cat(&[&k, &k_new], 2)?,
                    Tensor::cat(&[&v, &v_new], 2)?,
                ),
                None => (k_new, v_new),
            };
            let attended = self.attend_cat(&q, &k, &v, Some(past))?;
            cache.selfs[index] = Some((k, v));
            h = layer
                .self_norm
                .forward(&(residual + layer.self_attn.out.forward(&attended)?)?)?;
            let residual = h.clone();
            let q = self.split_heads(&layer.cross_attn.q.forward(&h)?)?;
            let (ck, cv) = &cache.cross[index];
            let attended = self.attend_cat(&q, ck, cv, None)?;
            h = layer
                .cross_norm
                .forward(&(residual + layer.cross_attn.out.forward(&attended)?)?)?;
            let residual = h.clone();
            let ffn = layer.fc2.forward(&layer.fc1.forward(&h)?.gelu_erf()?)?;
            h = layer.final_norm.forward(&(residual + ffn)?)?;
        }
        cache.length += n;
        let last = h.narrow(1, n - 1, 1)?.reshape((1, self.width))?;
        Ok(last.matmul(&self.embedding_t)?.flatten_all()?)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use super::*;

    /// Pure metadata check (zero forward passes): pinned BART static KV cache sizing matches
    /// `StaticKvCache::buffer_bytes` for 6 layers × 8 heads × 64 head_dim × 5120 positions × F32.
    #[test]
    fn pinned_bart_static_kv_buffer_bytes_matches_formula() {
        let bytes = StaticKvCache::buffer_bytes(6, 1, 8, 64, 5120, DType::F32);
        assert_eq!(bytes, 2 * 6 * 8 * 64 * 5120 * 4);
        assert_eq!(bytes, 125_829_120);
    }

    /// Pure boundary-validation test (zero model forward passes): `Decoder::start_with_capacity`
    /// rejects `capacity == 0` and `capacity > max_positions`, and `Decoder::step` rejects empty
    /// token slices, KV cache capacity overflow, and `max_positions` overflow with `Error::Request`
    /// without mutating `cache.len()`.
    #[test]
    fn decoder_capacity_and_step_boundary_errors_do_not_mutate_cache_len() {
        let width = 8;
        let heads = 2;
        let max_positions = 6;
        let device = Device::Cpu;
        let mut norm_weights = Weights::from_map(
            "boundary-test",
            HashMap::from([
                (
                    "ln.weight".to_string(),
                    Tensor::zeros(width, DType::F32, &device).unwrap(),
                ),
                (
                    "ln.bias".to_string(),
                    Tensor::zeros(width, DType::F32, &device).unwrap(),
                ),
            ]),
        );
        let decoder = Decoder {
            embedding: Tensor::zeros((16, width), DType::F32, &device).unwrap(),
            embedding_t: Tensor::zeros((width, 16), DType::F32, &device).unwrap(),
            positions: Tensor::zeros((max_positions + OFFSET, width), DType::F32, &device).unwrap(),
            norm_embedding: LayerNorm::take(&mut norm_weights, "ln", width, 1e-5, &device).unwrap(),
            layers: Vec::new(),
            heads,
            width,
            bytes: 0,
        };
        assert_eq!(decoder.max_positions(), max_positions);

        let dummy_memory = Tensor::zeros((1, 1, width), DType::F32, &device).unwrap();
        let err = decoder
            .start_with_capacity(&dummy_memory, 0)
            .err()
            .expect("capacity == 0 must fail");
        assert!(matches!(err, Error::Request(_)), "{err}");

        let err = decoder
            .start_with_capacity(&dummy_memory, max_positions + 1)
            .err()
            .expect("capacity > max_positions must fail");
        assert!(matches!(err, Error::Request(_)), "{err}");

        let mut cache = DecoderCache {
            cross: Vec::new(),
            self_kv: StaticKvCache::new(1, 1, heads, width / heads, 4, DType::F32, &device)
                .unwrap(),
            length: 2,
        };
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.capacity(), 4);

        let err = decoder.step(&mut cache, &[]).unwrap_err();
        assert!(matches!(err, Error::Request(_)), "{err}");
        assert_eq!(cache.len(), 2);

        // past (2) + n (3) = 5 > cache.capacity() (4), while <= max_positions (6).
        let err = decoder.step(&mut cache, &[0, 1, 2]).unwrap_err();
        assert!(matches!(err, Error::Request(_)), "{err}");
        assert_eq!(cache.len(), 2);

        // past (2) + n (5) = 7 > max_positions (6).
        let err = decoder.step(&mut cache, &[0, 1, 2, 3, 4]).unwrap_err();
        assert!(matches!(err, Error::Request(_)), "{err}");
        assert_eq!(cache.len(), 2);
    }
}
