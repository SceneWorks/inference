//! The H3 condition-encoder forward backed by [`candle_llm::CausalLm`] + [`candle_llm::TapPolicy`]:
//! token embedding → causal Qwen3-VL-32B decoder layers (`0..select_hidden`) → the hidden state
//! at [`SELECT_HIDDEN`](super::SELECT_HIDDEN). That `[B, L, 5120]` tensor is the `context` the
//! H3 DiT consumes, **one row per presentation token, none dropped** — the reference applies no
//! chat template, so there is no prefix to slice (see
//! [`APPLIES_CHAT_TEMPLATE`](super::tokenizer::APPLIES_CHAT_TEMPLATE)).
//!
//! # The off-by-one, stated once
//!
//! HF `output_hidden_states` indexing: `hidden_states[k]` is the state **after running `k` decoder
//! layers**, so `hidden_states[0]` is the raw embedding and `hidden_states[50]` — the card's "50th
//! layer" — is the OUTPUT of 0-indexed layer **49**. This encoder therefore:
//!
//! - loads and runs layers `0..=49` only (50 of the checkpoint's 64, via `EncoderLoadOptions`);
//! - never applies the final `norm` (`FinalNormPolicy::None`);
//! - never loads `lm_head`.
//!
//! # Store bf16, compute f32, host-streamed M5 envelope
//!
//! Weights load at `TE_STORE_DTYPE` (`BF16`) or packed (MLX affine / GGML) while `ComputePrecision::F32`
//! keeps norms, embeddings, attention, and matmul accumulation in `F32` (`upcast_projections = true`),
//! with `prefer_dequant_forward = true` (`QuantizedMode::Dequant`). Under rung-4 block streaming,
//! [`candle_llm::CausalLm::from_weights_host_streamed`] keeps decoder layers and `QEmbedding`
//! host-resident, transferring only the active layer window to GPU.

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Device, IndexOp, Tensor};
use candle_gen::grounding::{causal_mask, replace_seq};
use candle_gen::{CandleError, Result, Weights};
use candle_llm::core_llm::ComputePrecision;
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    Architecture, CausalLm, DeepStackFeatures, EncoderLoadOptions, FinalNormPolicy, ModelConfig,
    TapCombine, TapMaskMode, TapPolicy, TapPositions,
};

use super::MiniMaxH3TeConfig;

#[cfg(all(feature = "cuda", feature = "model-inference-proof"))]
#[cfg(test)]
mod residency_te;

/// Longest presentation the text-only rotary check permits.
///
/// A presentation past it is a typed error, never a silent truncation.
pub const MAX_TEXT_POSITIONS: usize = 16_384;

fn from_llm(e: candle_llm::Error) -> CandleError {
    match e {
        candle_llm::Error::Unsupported(m) => CandleError::Unsupported(m),
        candle_llm::Error::Canceled => CandleError::Canceled,
        other => CandleError::Msg(format!("minimax-h3 te: {other}")),
    }
}

fn h3_tap_policy(out_layer: usize) -> TapPolicy {
    TapPolicy::blocks(vec![out_layer])
        .with_final_norm(FinalNormPolicy::None)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::CausalWithPadding)
}

fn h3_model_config(cfg: &MiniMaxH3TeConfig) -> ModelConfig {
    ModelConfig {
        hidden_size: cfg.hidden_size as i32,
        intermediate_size: cfg.intermediate_size as i32,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads as i32,
        num_kv_heads: cfg.num_kv_heads as i32,
        head_dim: cfg.head_dim as i32,
        vocab_size: cfg.vocab_size as i32,
        rms_norm_eps: cfg.rms_norm_eps as f32,
        rope_theta: cfg.rope_theta,
        rope_scaling: None,
        tie_word_embeddings: false,
        architecture: Architecture::Qwen3Vl,
        max_position_embeddings: MAX_TEXT_POSITIONS as i32,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section: Some([
            cfg.mrope_section[0] as i32,
            cfg.mrope_section[1] as i32,
            cfg.mrope_section[2] as i32,
        ]),
        uniform_sliding: None,
        gemma4: None,
        stored_overrides: Default::default(),
    }
}

/// Insert one projection or embedding from `candle_gen::Weights` into `tensors`/`native`,
/// preserving checkpoint-native projections and packed affine triples (`.weight` U32 + `.scales`
/// + `.biases`) without float casting.
fn collect_weight_entry(
    w: &Weights,
    base: &str,
    allow_native: bool,
    tensors: &mut HashMap<String, Tensor>,
    native: &mut HashMap<
        String,
        std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>,
    >,
) -> Result<()> {
    let w_key = format!("{base}.weight");
    if allow_native {
        if let Some(op) = w
            .native_linear(base, false)?
            .and_then(|l| l.native_weight())
        {
            native.insert(w_key, op);
            return Ok(());
        }
    }
    let scales_key = format!("{base}.scales");
    if w.contains(&scales_key) {
        let weight = w.require(&w_key)?;
        if weight.dtype() != DType::U32 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te: packed `{base}` has `{w_key}` dtype {:?} rather than U32",
                weight.dtype()
            )));
        }
        tensors.insert(w_key, weight);
        tensors.insert(scales_key.clone(), w.require(&scales_key)?);
        let biases_key = format!("{base}.biases");
        tensors.insert(biases_key.clone(), w.require(&biases_key)?);
    } else {
        tensors.insert(w_key.clone(), w.require(&w_key)?);
    }
    Ok(())
}

/// MiniMax-H3's Qwen3-VL-32B condition encoder, backed by [`candle_llm::CausalLm`].
pub struct MiniMaxH3TextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
    image_token_id: u32,
    /// `<|video_pad|>`'s id — read only by [`Self::forward_with_references`]; `fl2va` never emits
    /// this pad, which is what keeps the two grounded paths distinguishable.
    video_token_id: u32,
    mrope_section: [usize; 3],
}

impl MiniMaxH3TextEncoder {
    /// The complete prepared stack is host-resident. Only the current window is copied to `device`.
    pub(crate) fn prepare_streamed(
        &mut self,
        _cfg: &MiniMaxH3TeConfig,
        device: &Device,
    ) -> Result<()> {
        let window = crate::residency::current().map_or(1, |p| p.window);
        self.lm
            .prepare_host_streamed(device, window)
            .map_err(from_llm)
    }

    /// Load from the `text_encoder` weights under `prefix` (normally
    /// [`LM_PREFIX`](super::LM_PREFIX) = `"model.language_model"`):
    /// `{prefix}.embed_tokens.weight` and `{prefix}.layers.{i}.…` for `i` in `0..select_hidden`.
    ///
    /// Deliberately loads **only** the layers it will run — `{prefix}.norm.weight`, layers
    /// `select_hidden..num_layers` and `lm_head.weight` are never touched.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MiniMaxH3TeConfig,
        dtype: DType,
    ) -> Result<Self> {
        let started = std::time::Instant::now();
        let before = candle_gen::quant::repack::profile::snapshot();
        let te = Self::build(w, prefix, cfg, dtype)?;
        let after = candle_gen::quant::repack::profile::snapshot();
        let (tensors, bytes) = w.keys().fold((0usize, 0usize), |(n, b), k| {
            let bytes = w
                .require(k)
                .map_or(0, |t| t.elem_count() * t.dtype().size_in_bytes());
            (n + 1, b + bytes)
        });
        let (calls, parts_s, repack_s, upload_s) = (
            after.0.saturating_sub(before.0),
            after.1 - before.1,
            after.2 - before.2,
            after.3 - before.3,
        );
        tracing::info!(
            layers = te.num_loaded_layers(),
            tensors,
            source_gib = bytes as f64 / (1u64 << 30) as f64,
            elapsed_s = started.elapsed().as_secs_f64(),
            packed_tensors = calls,
            parts_s,
            repack_s,
            upload_s,
            "minimax-h3 te: from_weights"
        );
        Ok(te)
    }

    fn build(w: &Weights, prefix: &str, cfg: &MiniMaxH3TeConfig, dtype: DType) -> Result<Self> {
        let out_layer = cfg.out_layer()?;
        if out_layer >= cfg.num_layers {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te: select_hidden {} needs layer {out_layer} but the encoder has {} \
                 layers",
                cfg.select_hidden, cfg.num_layers
            )));
        }
        if !cfg.mrope_interleaved {
            return Err(CandleError::Msg(
                "minimax-h3 te: mrope_interleaved is false, but this port implements only the \
                 interleaved Qwen3-VL section assignment"
                    .into(),
            ));
        }

        let mut tensors: HashMap<String, Tensor> = HashMap::new();
        let mut native = HashMap::new();
        let embed_base = format!("{prefix}.embed_tokens");
        collect_weight_entry(w, &embed_base, false, &mut tensors, &mut native)?;

        for i in 0..=out_layer {
            let lp = format!("{prefix}.layers.{i}");
            // Dense-by-policy guards (sc-14980): refuse packed triples under norm keys with the
            // exact TEXT_ENCODER policy attribution.
            for norm in [
                format!("{lp}.input_layernorm"),
                format!("{lp}.post_attention_layernorm"),
                format!("{lp}.self_attn.q_norm"),
                format!("{lp}.self_attn.k_norm"),
            ] {
                crate::quant::guard_dense(w, crate::quant::TEXT_ENCODER, &norm)?;
                let w_key = format!("{norm}.weight");
                tensors.insert(w_key.clone(), w.require(&w_key)?);
            }
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                collect_weight_entry(w, &format!("{lp}.{proj}"), true, &mut tensors, &mut native)?;
            }
        }

        let device = match w.host_packed_target().or_else(|| w.device()) {
            Some(d) => d.clone(),
            None => w
                .require(&format!("{prefix}.embed_tokens.weight"))?
                .device()
                .clone(),
        };

        let policy = h3_tap_policy(out_layer);
        let model_cfg = h3_model_config(cfg);
        let stream_policy = crate::residency::current();
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers)
            .map_err(|e| CandleError::Msg(format!("minimax-h3 te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32)
            .with_prefer_dequant_forward(true)
            .with_cpu_pinned_embeddings(
                stream_policy.is_some() || w.contains(&format!("{embed_base}.scales")),
            );

        let llm_weights = LlmWeights::from_map_with_native(tensors, native, device.clone());
        let lm = if let Some(sp) = stream_policy {
            CausalLm::from_weights_host_streamed(
                &llm_weights,
                prefix,
                model_cfg,
                None,
                dtype,
                &sp.device,
                sp.window,
                &options,
            )
            .map_err(from_llm)?
        } else {
            CausalLm::from_weights_on_device_with_options(
                &llm_weights,
                prefix,
                model_cfg,
                None,
                dtype,
                &device,
                &options,
            )
            .map_err(from_llm)?
        };

        Ok(Self {
            lm,
            policy,
            image_token_id: cfg.image_token_id,
            video_token_id: cfg.video_token_id,
            mrope_section: cfg.mrope_section,
        })
    }

    /// How many decoder layers were actually loaded — `select_hidden`, not `num_layers`.
    pub fn num_loaded_layers(&self) -> usize {
        self.lm.loaded_layers()
    }

    /// Device bytes the loaded projections hold (the embedding table included when dense).
    pub fn nbytes(&self) -> usize {
        self.lm.weight_census().total().resident_bytes as usize
    }

    /// Text-only (`t2va`) conditioning. `input_ids`: `[b, s]` u32; `attention_mask`: `[b, s]`
    /// (non-zero = attend). Returns the DiT context `[b, s, hidden]` in f32 — one row per
    /// presentation token.
    pub fn forward(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        if s > MAX_TEXT_POSITIONS {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te: a {s}-token presentation exceeds the {MAX_TEXT_POSITIONS}-position \
                 rotary table"
            )));
        }
        let mask = self.mask(attention_mask, b, s)?;
        let hidden = self.embed(input_ids)?;
        let cancel_policy = crate::residency::current();
        let cancel = cancel_policy.as_ref().map(|p| p.cancel.to_llm());
        self.lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Additive(&mask),
                None,
                cancel.as_ref(),
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    /// **Vision-grounded** conditioning (the `fl2va` image path).
    pub fn forward_with_images(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        image_embeds: &[Tensor],
        deepstack: &[Vec<Tensor>],
        grids: &[[i32; 3]],
    ) -> Result<Tensor> {
        self.forward_grounded(
            input_ids,
            attention_mask,
            image_embeds,
            deepstack,
            grids,
            &[self.image_token_id],
        )
    }

    /// The **`ref2va`** grounded forward (sc-17157): splice reference features into runs of *both*
    /// `<|image_pad|>` and `<|video_pad|>`.
    pub fn forward_with_references(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        embeds: &[Tensor],
        deepstack: &[Vec<Tensor>],
        grids: &[[i32; 3]],
    ) -> Result<Tensor> {
        self.forward_grounded(
            input_ids,
            attention_mask,
            embeds,
            deepstack,
            grids,
            &[self.image_token_id, self.video_token_id],
        )
    }

    fn forward_grounded(
        &self,
        input_ids: &Tensor,
        attention_mask: &Tensor,
        image_embeds: &[Tensor],
        deepstack: &[Vec<Tensor>],
        grids: &[[i32; 3]],
        pad_ids: &[u32],
    ) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        if b != 1 {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te (grounded): the vision splice is single-batch, got b = {b}"
            )));
        }
        let ids: Vec<u32> = input_ids.i(0)?.to_dtype(DType::U32)?.to_vec1::<u32>()?;

        let blocks = vision_pad_runs(&ids, pad_ids);
        if blocks.is_empty() {
            return Err(CandleError::Msg(
                "minimax-h3 te (grounded): presentation has no vision-pad tokens".into(),
            ));
        }
        if blocks.len() != image_embeds.len() || blocks.len() != grids.len() {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te (grounded): {} vision-pad run(s) but {} embeds / {} grids",
                blocks.len(),
                image_embeds.len(),
                grids.len()
            )));
        }

        let mut hidden = self.embed(input_ids)?;
        for (k, &(start, len)) in blocks.iter().enumerate() {
            if image_embeds[k].dim(0)? != len {
                return Err(CandleError::Msg(format!(
                    "minimax-h3 te (grounded): reference {k} has {} vision tokens but its pad run \
                     is {len}",
                    image_embeds[k].dim(0)?
                )));
            }
            let img = image_embeds[k].unsqueeze(0)?.to_dtype(hidden.dtype())?;
            hidden = replace_seq(&hidden, &img, start, start + len, s)?;
        }

        let (pt_i64, ph_i64, pw_i64) = mrope_positions_multi(&ids, pad_ids, grids);
        let pt: Vec<i32> = pt_i64.into_iter().map(|v| v as i32).collect();
        let ph: Vec<i32> = ph_i64.into_iter().map(|v| v as i32).collect();
        let pw: Vec<i32> = pw_i64.into_iter().map(|v| v as i32).collect();
        let mask = self.mask(attention_mask, b, s)?;

        // DeepStack features concatenated per layer across references in block order.
        let visual_pos_mask: Vec<bool> = ids.iter().map(|id| pad_ids.contains(id)).collect();
        let max_ds_depth = deepstack.iter().map(Vec::len).max().unwrap_or(0);
        let hidden_dim = self.lm.config().hidden_size as usize;
        let mut ds_layers = Vec::with_capacity(max_ds_depth);
        for layer_idx in 0..max_ds_depth {
            let mut parts: Vec<Tensor> = Vec::with_capacity(blocks.len());
            for (k, &(_, len)) in blocks.iter().enumerate() {
                if let Some(feat) = deepstack.get(k).and_then(|d| d.get(layer_idx)) {
                    parts.push(feat.to_dtype(hidden.dtype())?);
                } else {
                    parts.push(Tensor::zeros(
                        (len, hidden_dim),
                        hidden.dtype(),
                        hidden.device(),
                    )?);
                }
            }
            let refs: Vec<&Tensor> = parts.iter().collect();
            ds_layers.push(Tensor::cat(&refs, 0)?);
        }
        let ds_opt = (!ds_layers.is_empty()).then_some(DeepStackFeatures {
            visual_pos_mask: &visual_pos_mask,
            features: &ds_layers,
        });

        let cancel_policy = crate::residency::current();
        let cancel = cancel_policy.as_ref().map(|p| p.cancel.to_llm());
        self.lm
            .encode_taps_from_embeds(
                &hidden,
                TapPositions::MropeInterleaved {
                    positions: [&pt, &ph, &pw],
                    sections: Some(self.mrope_section),
                },
                AttnMask::Additive(&mask),
                ds_opt,
                cancel.as_ref(),
                &self.policy,
            )
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }

    /// Token-embedding lookup, widened to `F32` compute dtype on the input device.
    fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        let rows = self.lm.embed(input_ids).map_err(from_llm)?;
        if rows.device().same_device(input_ids.device()) {
            Ok(rows)
        } else {
            Ok(rows.to_device(input_ids.device())?)
        }
    }

    /// Additive `[b, 1, s, s]` mask: causal, plus `-inf` on any key a row's `attention_mask` marks
    /// as padding.
    fn mask(&self, attention_mask: &Tensor, b: usize, s: usize) -> Result<Tensor> {
        let dims = attention_mask.dims();
        if dims != [b, s] {
            return Err(CandleError::Msg(format!(
                "minimax-h3 te: attention_mask must be [{b}, {s}], got {dims:?}"
            )));
        }
        let dev = attention_mask.device();
        let causal = causal_mask(b, s, dev)?;
        let keep = attention_mask.to_dtype(DType::F32)?;
        let pad = keep
            .eq(0f32)?
            .where_cond(
                &Tensor::full(f32::NEG_INFINITY, (b, s), dev)?,
                &Tensor::zeros((b, s), DType::F32, dev)?,
            )?
            .reshape((b, 1, 1, s))?;
        Ok(causal.broadcast_add(&pad)?)
    }
}

/// Vision spatial merge — the LM sees one token per `merge²` patches (Qwen3-VL
/// `spatial_merge_size`).
const SPATIAL_MERGE: i32 = 2;

/// Contiguous runs of **any** of `pad_ids`, as `(start, len)` in sequence order.
fn vision_pad_runs(ids: &[u32], pad_ids: &[u32]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0usize;
    while i < ids.len() {
        if pad_ids.contains(&ids[i]) {
            let start = i;
            let first = ids[i];
            while i < ids.len() && ids[i] == first {
                i += 1;
            }
            runs.push((start, i - start));
        } else {
            i += 1;
        }
    }
    runs
}

/// Multi-pad 3-D MRoPE positions (mirrors Qwen3-VL `get_rope_index`).
fn mrope_positions_multi(
    ids: &[u32],
    pad_ids: &[u32],
    grids: &[[i32; 3]],
) -> (Vec<i64>, Vec<i64>, Vec<i64>) {
    let (mut pt, mut ph, mut pw) = (Vec::new(), Vec::new(), Vec::new());
    let mut cur = 0i64;
    let mut img_k = 0usize;
    let mut i = 0usize;
    while i < ids.len() {
        if pad_ids.contains(&ids[i]) && img_k < grids.len() {
            let g = grids[img_k];
            let (llm_h, llm_w) = (
                i64::from(g[1] / SPATIAL_MERGE),
                i64::from(g[2] / SPATIAL_MERGE),
            );
            let step = i64::from(g[1].max(g[2]) / SPATIAL_MERGE);
            for idx in 0..(llm_h * llm_w) {
                pt.push(cur);
                ph.push(cur + idx / llm_w);
                pw.push(cur + idx % llm_w);
            }
            cur += step;
            i += (llm_h * llm_w) as usize;
            img_k += 1;
        } else {
            pt.push(cur);
            ph.push(cur);
            pw.push(cur);
            cur += 1;
            i += 1;
        }
    }
    (pt, ph, pw)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::rms_weighted;
    use candle_gen::candle_core::Device;
    use std::collections::HashMap;

    fn tiny_cfg() -> MiniMaxH3TeConfig {
        MiniMaxH3TeConfig {
            hidden_size: 8,
            num_layers: 4,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 4,
            intermediate_size: 12,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            vocab_size: 16,
            select_hidden: 3,
            image_token_id: 5,
            video_token_id: 6,
            vision_start_token_id: 7,
            vision_end_token_id: 8,
            mrope_section: [1, 1, 0],
            mrope_interleaved: true,
        }
    }

    fn tiny_weights(cfg: &MiniMaxH3TeConfig, store: DType) -> Weights {
        let dev = Device::Cpu;
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        let t = |shape: &[usize], seed: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.2)
                .collect();
            Tensor::from_vec(v, shape, &dev)
                .unwrap()
                .to_dtype(store)
                .unwrap()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        m.insert(
            "lm.embed_tokens.weight".into(),
            t(&[cfg.vocab_size, hidden], 0.1),
        );
        m.insert("lm.norm.weight".into(), t(&[hidden], 0.2));
        m.insert("lm_head.weight".into(), t(&[cfg.vocab_size, hidden], 0.3));
        for i in 0..cfg.num_layers {
            let p = format!("lm.layers.{i}");
            let s = i as f32;
            m.insert(format!("{p}.input_layernorm.weight"), t(&[hidden], s + 0.4));
            m.insert(
                format!("{p}.post_attention_layernorm.weight"),
                t(&[hidden], s + 0.5),
            );
            m.insert(
                format!("{p}.self_attn.q_proj.weight"),
                t(&[nh * hd, hidden], s + 0.6),
            );
            m.insert(
                format!("{p}.self_attn.k_proj.weight"),
                t(&[nkv * hd, hidden], s + 0.7),
            );
            m.insert(
                format!("{p}.self_attn.v_proj.weight"),
                t(&[nkv * hd, hidden], s + 0.8),
            );
            m.insert(
                format!("{p}.self_attn.o_proj.weight"),
                t(&[hidden, nh * hd], s + 0.9),
            );
            m.insert(format!("{p}.self_attn.q_norm.weight"), t(&[hd], s + 1.0));
            m.insert(format!("{p}.self_attn.k_norm.weight"), t(&[hd], s + 1.1));
            m.insert(
                format!("{p}.mlp.gate_proj.weight"),
                t(&[inter, hidden], s + 1.2),
            );
            m.insert(
                format!("{p}.mlp.up_proj.weight"),
                t(&[inter, hidden], s + 1.3),
            );
            m.insert(
                format!("{p}.mlp.down_proj.weight"),
                t(&[hidden, inter], s + 1.4),
            );
        }
        Weights::from_map(m)
    }

    fn packable_cfg() -> MiniMaxH3TeConfig {
        MiniMaxH3TeConfig {
            hidden_size: 64,
            num_layers: 3,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 16,
            intermediate_size: 64,
            select_hidden: 2,
            vocab_size: 64,
            ..tiny_cfg()
        }
    }

    fn packable_projections(cfg: &MiniMaxH3TeConfig) -> Vec<(String, usize, usize)> {
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        let (hidden, inter) = (cfg.hidden_size, cfg.intermediate_size);
        vec![
            ("self_attn.q_proj".into(), nh * hd, hidden),
            ("self_attn.k_proj".into(), nkv * hd, hidden),
            ("self_attn.v_proj".into(), nkv * hd, hidden),
            ("self_attn.o_proj".into(), hidden, nh * hd),
            ("mlp.gate_proj".into(), inter, hidden),
            ("mlp.up_proj".into(), inter, hidden),
            ("mlp.down_proj".into(), hidden, inter),
        ]
    }

    fn packable_weights(
        cfg: &MiniMaxH3TeConfig,
        packed: bool,
    ) -> (Weights, HashMap<String, Tensor>) {
        let dev = Device::Cpu;
        let hd = cfg.head_dim;
        let t = |shape: &[usize], seed: f32| {
            let n: usize = shape.iter().product();
            let v: Vec<f32> = (0..n)
                .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.2)
                .collect();
            Tensor::from_vec(v, shape, &dev).unwrap()
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        let mut grids: HashMap<String, Tensor> = HashMap::new();

        if packed {
            let grid = crate::quant::testkit::insert_packed(
                &mut m,
                "lm.embed_tokens",
                cfg.vocab_size,
                cfg.hidden_size,
                1,
            );
            grids.insert("lm.embed_tokens.weight".into(), grid);
        } else {
            m.insert(
                "lm.embed_tokens.weight".into(),
                t(&[cfg.vocab_size, cfg.hidden_size], 0.1),
            );
        }

        for i in 0..cfg.num_layers {
            let p = format!("lm.layers.{i}");
            let s = i as f32;
            m.insert(
                format!("{p}.input_layernorm.weight"),
                t(&[cfg.hidden_size], s + 0.4),
            );
            m.insert(
                format!("{p}.post_attention_layernorm.weight"),
                t(&[cfg.hidden_size], s + 0.5),
            );
            m.insert(format!("{p}.self_attn.q_norm.weight"), t(&[hd], s + 1.0));
            m.insert(format!("{p}.self_attn.k_norm.weight"), t(&[hd], s + 1.1));
            for (n, (suffix, out, in_)) in packable_projections(cfg).into_iter().enumerate() {
                let base = format!("{p}.{suffix}");
                if packed {
                    let grid = crate::quant::testkit::insert_packed(
                        &mut m,
                        &base,
                        out,
                        in_,
                        i * 7 + n + 2,
                    );
                    grids.insert(format!("{base}.weight"), grid);
                } else {
                    m.insert(format!("{base}.weight"), t(&[out, in_], s + n as f32 * 0.1));
                }
            }
        }
        (Weights::from_map(m), grids)
    }

    fn ids(v: &[u32]) -> Tensor {
        Tensor::from_vec(v.to_vec(), (1, v.len()), &Device::Cpu).unwrap()
    }

    fn ones_mask(n: usize) -> Tensor {
        Tensor::ones((1, n), DType::F32, &Device::Cpu).unwrap()
    }

    fn flat(t: &Tensor) -> Vec<f32> {
        t.flatten_all().unwrap().to_vec1::<f32>().unwrap()
    }

    #[test]
    fn a_packed_tier_packs_every_projection_and_the_token_table() {
        let cfg = packable_cfg();
        let (w, _) = packable_weights(&cfg, true);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();

        assert!(
            te.lm.is_embedding_quantized(),
            "`.embed_tokens` is a TE_PACK_SUFFIXES entry — it must load packed"
        );
        assert!(te.lm.is_quantized(), "projections must load packed");
        assert_eq!(te.num_loaded_layers(), cfg.select_hidden);

        let (dense_w, _) = packable_weights(&cfg, false);
        let dense = MiniMaxH3TextEncoder::from_weights(&dense_w, "lm", &cfg, DType::F32).unwrap();
        assert!(
            te.nbytes() < dense.nbytes(),
            "packed {} must be smaller than dense {}",
            te.nbytes(),
            dense.nbytes()
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_packed_te_forward_matches_its_dense_grid() {
        let forced_materialized = std::env::var("SCENEWORKS_H3_ATTENTION_ROUTE")
            .ok()
            .as_deref()
            == Some("materialized");
        crate::nn::reset_attention_execution_report();
        let device = match std::env::var("SCENEWORKS_H3_STREAM_PROOF_DEVICE")
            .ok()
            .as_deref()
        {
            None => Device::Cpu,
            Some("cuda:0") => {
                Device::new_cuda(0).expect("explicit CUDA proof requires logical GPU0")
            }
            Some(other) => panic!("unsupported explicit H3 proof device: {other}"),
        };
        fn on_device(weights: &Weights, device: &Device) -> Weights {
            Weights::from_map(
                weights
                    .keys()
                    .map(|key| {
                        (
                            key.clone(),
                            weights.require(key).unwrap().to_device(device).unwrap(),
                        )
                    })
                    .collect(),
            )
        }
        let cfg = packable_cfg();
        let (packed_w, grids) = packable_weights(&cfg, true);

        let mut dense_map: HashMap<String, Tensor> = HashMap::new();
        for k in packed_w.keys() {
            if k.ends_with(".scales") || k.ends_with(".biases") {
                continue;
            }
            let t = match grids.get(k) {
                Some(grid) => grid.clone(),
                None => packed_w.require(k).unwrap(),
            };
            dense_map.insert(k.clone(), t);
        }
        let dense_w = Weights::from_map(dense_map);

        let packed = MiniMaxH3TextEncoder::from_weights(
            &on_device(&packed_w, &device),
            "lm",
            &cfg,
            DType::F32,
        )
        .unwrap();
        let dense = MiniMaxH3TextEncoder::from_weights(
            &on_device(&dense_w, &device),
            "lm",
            &cfg,
            DType::F32,
        )
        .unwrap();
        assert!(packed.lm.is_embedding_quantized());
        assert!(!dense.lm.is_embedding_quantized());

        let tokens = ids(&[1, 4, 9, 2, 11]).to_device(&device).unwrap();
        let mask = ones_mask(5).to_device(&device).unwrap();
        let got = packed.forward(&tokens, &mask).unwrap();
        let want = dense.forward(&tokens, &mask).unwrap();
        let drift = candle_gen::testkit::tensor_peak_rel_or_abs(&got, &want);
        println!("[te] packed vs dense-grid rel-max-abs = {drift:.3e}");
        assert!(
            drift < 5e-3,
            "the Q4_1 repack is lossless up to the f16 scale/bias cast; got {drift:.3e}"
        );

        let mut packed =
            MiniMaxH3TextEncoder::from_weights(&packed_w, "lm", &cfg, DType::F32).unwrap();
        let mut dense =
            MiniMaxH3TextEncoder::from_weights(&dense_w, "lm", &cfg, DType::F32).unwrap();
        let request = crate::residency::tests::request();
        let guard = crate::residency::RequestGuard::enter(
            &request,
            candle_gen::gen_core::LoadShape::DeferredMaterialization,
            &device,
        )
        .unwrap();
        packed.prepare_streamed(&cfg, &device).unwrap();
        dense.prepare_streamed(&cfg, &device).unwrap();
        for (encoder, resident) in [(&packed, &got), (&dense, &want)] {
            let output = encoder.forward(&tokens, &mask).unwrap();
            assert!(candle_gen::testkit::tensor_peak_rel_or_abs(&output, resident) <= 1e-5);
        }
        drop(guard);
        assert!(crate::residency::current().is_none());

        let _ = forced_materialized;
        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::the_packed_te_forward_matches_its_dense_grid");
    }

    #[test]
    fn a_packed_tensor_under_a_dense_by_policy_te_key_is_refused() {
        let cfg = packable_cfg();
        for dense_key in [
            "lm.layers.0.self_attn.q_norm",
            "lm.layers.0.self_attn.k_norm",
            "lm.layers.0.input_layernorm",
            "lm.layers.0.post_attention_layernorm",
        ] {
            let (w, _) = packable_weights(&cfg, false);
            let mut map: HashMap<String, Tensor> = w
                .keys()
                .map(|k| (k.clone(), w.require(k).unwrap()))
                .collect();
            crate::quant::testkit::insert_packed(&mut map, dense_key, 64, 64, 3);
            let msg = match MiniMaxH3TextEncoder::from_weights(
                &Weights::from_map(map),
                "lm",
                &cfg,
                DType::F32,
            ) {
                Ok(_) => panic!("a packed `{dense_key}` must be refused, not loaded"),
                Err(e) => e.to_string(),
            };
            assert!(msg.contains(dense_key), "{msg}");
            assert!(msg.contains("MLX-PACKED"), "{msg}");
            assert!(msg.contains(&format!("minimax-h3 te {dense_key}")), "{msg}");
            assert!(msg.contains("TE_DENSE_BY_POLICY"), "{msg}");
        }
    }

    #[test]
    fn a_packed_marker_over_a_float_token_table_is_refused() {
        let cfg = packable_cfg();
        let (w, _) = packable_weights(&cfg, true);
        let mut map: HashMap<String, Tensor> = w
            .keys()
            .map(|k| (k.clone(), w.require(k).unwrap()))
            .collect();
        map.insert(
            "lm.embed_tokens.weight".into(),
            Tensor::zeros((cfg.vocab_size, 8), DType::F32, &Device::Cpu).unwrap(),
        );
        let msg = match MiniMaxH3TextEncoder::from_weights(
            &Weights::from_map(map),
            "lm",
            &cfg,
            DType::F32,
        ) {
            Ok(_) => panic!("a float table under a packed marker must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(msg.contains("rather than U32"), "{msg}");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn only_the_selected_layers_are_loaded_and_run() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        assert_eq!(te.num_loaded_layers(), cfg.select_hidden);
        assert_eq!(te.num_loaded_layers(), 3);
        assert!(te.num_loaded_layers() < cfg.num_layers);
        let out = te.forward(&ids(&[1, 2, 3, 4]), &ones_mask(4)).unwrap();
        assert_eq!(out.dims(), &[1, 4, cfg.hidden_size]);
        assert_eq!(out.dtype(), DType::F32);
        assert!(flat(&out).iter().all(|x| x.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::only_the_selected_layers_are_loaded_and_run");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_tap_index_moves_the_context_in_both_directions() {
        let base = tiny_cfg();
        let w = tiny_weights(&base, DType::F32);
        let run = |select: usize| {
            let mut c = base.clone();
            c.select_hidden = select;
            flat(
                &MiniMaxH3TextEncoder::from_weights(&w, "lm", &c, DType::F32)
                    .unwrap()
                    .forward(&ids(&[1, 2, 3, 4]), &ones_mask(4))
                    .unwrap(),
            )
        };
        let at = run(3);
        assert_ne!(at, run(2), "hidden_states[k-1] must differ from [k]");
        assert_ne!(at, run(4), "hidden_states[k+1] must differ from [k]");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::the_tap_index_moves_the_context_in_both_directions");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_context_is_pre_final_norm() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        let out = te.forward(&ids(&[1, 2, 3, 4]), &ones_mask(4)).unwrap();
        let normed = rms_weighted(
            &out,
            &w.require("lm.norm.weight").unwrap(),
            cfg.rms_norm_eps,
        )
        .unwrap();
        assert_ne!(
            flat(&out),
            flat(&normed),
            "the tap must be the pre-final-norm residual stream"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::the_context_is_pre_final_norm");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn bf16_store_is_bit_identical_to_an_f32_store() {
        let cfg = tiny_cfg();
        let w_f32 = tiny_weights(&cfg, DType::F32);
        let w_bf16 = {
            let mut m = HashMap::new();
            for k in w_f32.keys().cloned().collect::<Vec<_>>() {
                let t = w_f32.require(&k).unwrap().to_dtype(DType::BF16).unwrap();
                m.insert(k, t);
            }
            Weights::from_map(m)
        };
        let w_ref = {
            let mut m = HashMap::new();
            for k in w_f32.keys().cloned().collect::<Vec<_>>() {
                let t = w_f32
                    .require(&k)
                    .unwrap()
                    .to_dtype(DType::BF16)
                    .unwrap()
                    .to_dtype(DType::F32)
                    .unwrap();
                m.insert(k, t);
            }
            Weights::from_map(m)
        };

        let run = |w: &Weights, store: DType| {
            flat(
                &MiniMaxH3TextEncoder::from_weights(w, "lm", &cfg, store)
                    .unwrap()
                    .forward(&ids(&[1, 2, 3, 4]), &ones_mask(4))
                    .unwrap(),
            )
        };
        let a = run(&w_ref, DType::F32);
        let b = run(&w_bf16, DType::BF16);
        assert!(a.iter().all(|x| x.is_finite()));
        assert_eq!(
            a, b,
            "a bf16 store must compute exactly what an f32 store does"
        );

        let te = MiniMaxH3TextEncoder::from_weights(&w_bf16, "lm", &cfg, DType::BF16).unwrap();
        let dense = MiniMaxH3TextEncoder::from_weights(&w_ref, "lm", &cfg, DType::F32).unwrap();
        assert!(te.nbytes() < dense.nbytes());

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::bf16_store_is_bit_identical_to_an_f32_store");
    }

    #[test]
    fn a_contiguous_mrope_declaration_is_refused() {
        let mut cfg = tiny_cfg();
        cfg.mrope_interleaved = false;
        let w = tiny_weights(&cfg, DType::F32);
        let e = match MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32) {
            Ok(_) => panic!("a contiguous mrope declaration must be refused"),
            Err(e) => e.to_string(),
        };
        assert!(e.contains("mrope_interleaved"), "unexpected error: {e}");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_attention_mask_is_not_ignored() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        let tokens = ids(&[1, 2, 3, 4]);
        let all = te.forward(&tokens, &ones_mask(4)).unwrap();
        let masked = te
            .forward(
                &tokens,
                &Tensor::from_vec(vec![1f32, 0., 1., 1.], (1, 4), &Device::Cpu).unwrap(),
            )
            .unwrap();
        assert_ne!(flat(&all), flat(&masked));
        let a = flat(&all.i((0, 0)).unwrap());
        let b = flat(&masked.i((0, 0)).unwrap());
        assert_eq!(a, b, "masking key 1 must not move row 0");
        assert!(flat(&masked).iter().all(|x| x.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::the_attention_mask_is_not_ignored");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn the_vision_splice_and_deepstack_both_reach_the_output() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        let dev = Device::Cpu;
        let tokens = ids(&[1, 5, 5, 5, 5, 2]);
        let mask = ones_mask(6);
        let embeds =
            vec![(Tensor::ones((4, cfg.hidden_size), DType::F32, &dev).unwrap() * 0.5).unwrap()];
        let zeros = vec![(0..3)
            .map(|_| Tensor::zeros((4, cfg.hidden_size), DType::F32, &dev).unwrap())
            .collect::<Vec<_>>()];
        let nonzero = vec![(0..3)
            .map(|k| {
                (Tensor::ones((4, cfg.hidden_size), DType::F32, &dev).unwrap()
                    * (0.05 * (k + 1) as f64))
                    .unwrap()
            })
            .collect::<Vec<_>>()];
        let grids = [[1i32, 4, 4]];

        let with_zero_ds = te
            .forward_with_images(&tokens, &mask, &embeds, &zeros, &grids)
            .unwrap();
        let with_real_ds = te
            .forward_with_images(&tokens, &mask, &embeds, &nonzero, &grids)
            .unwrap();
        assert_eq!(with_zero_ds.dims(), &[1, 6, cfg.hidden_size]);
        assert!(flat(&with_zero_ds).iter().all(|x| x.is_finite()));
        assert_ne!(
            flat(&with_zero_ds),
            flat(&with_real_ds),
            "deepstack features must reach the output"
        );

        let other =
            vec![(Tensor::ones((4, cfg.hidden_size), DType::F32, &dev).unwrap() * -0.5).unwrap()];
        let swapped = te
            .forward_with_images(&tokens, &mask, &other, &zeros, &grids)
            .unwrap();
        assert_ne!(flat(&with_zero_ds), flat(&swapped));

        let text_only = te.forward(&tokens, &mask).unwrap();
        assert_ne!(flat(&text_only), flat(&with_zero_ds));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::encoder::tests::the_vision_splice_and_deepstack_both_reach_the_output");
    }

    #[test]
    fn a_reference_count_mismatch_is_a_typed_error() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        let dev = Device::Cpu;
        let tokens = ids(&[1, 5, 5, 5, 5, 2]);
        let embeds = vec![
            Tensor::zeros((4, cfg.hidden_size), DType::F32, &dev).unwrap(),
            Tensor::zeros((4, cfg.hidden_size), DType::F32, &dev).unwrap(),
        ];
        let ds = vec![Vec::new(), Vec::new()];
        let e = te
            .forward_with_images(
                &tokens,
                &ones_mask(6),
                &embeds,
                &ds,
                &[[1, 4, 4], [1, 4, 4]],
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("vision-pad run"), "unexpected error: {e}");

        let e = te
            .forward_with_images(
                &ids(&[1, 2]),
                &ones_mask(2),
                &embeds[..1],
                &ds[..1],
                &[[1, 4, 4]],
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("no vision-pad tokens"), "unexpected error: {e}");
    }

    #[test]
    fn an_overlong_presentation_is_refused_not_truncated() {
        let cfg = tiny_cfg();
        let w = tiny_weights(&cfg, DType::F32);
        let te = MiniMaxH3TextEncoder::from_weights(&w, "lm", &cfg, DType::F32).unwrap();
        let n = MAX_TEXT_POSITIONS + 1;
        let tokens = Tensor::zeros((1, n), DType::U32, &Device::Cpu).unwrap();
        let e = te
            .forward(
                &tokens,
                &Tensor::ones((1, n), DType::F32, &Device::Cpu).unwrap(),
            )
            .unwrap_err()
            .to_string();
        assert!(e.contains("rotary table"), "unexpected error: {e}");
    }

    const IMG: u32 = 151_655;
    const VID: u32 = 151_656;

    #[test]
    fn a_vision_run_never_spans_two_different_pads() {
        let ids = [9u32, IMG, IMG, VID, VID, VID, 9, VID, 9];
        assert_eq!(
            vision_pad_runs(&ids, &[IMG, VID]),
            vec![(1, 2), (3, 3), (7, 1)],
            "adjacent image and video pads are separate runs"
        );
        assert_eq!(vision_pad_runs(&ids, &[IMG]), vec![(1, 2)]);
        assert!(vision_pad_runs(&[1, 2, 3], &[IMG, VID]).is_empty());
    }

    #[test]
    fn the_multi_pad_scan_reduces_to_the_shared_single_pad_one() {
        use candle_gen::grounding::{image_blocks, mrope_positions};
        let grids = [[1, 4, 4], [1, 2, 4]];
        let ids = [7u32, IMG, IMG, IMG, IMG, 7, 7, IMG, IMG, 7];
        assert_eq!(vision_pad_runs(&ids, &[IMG]), image_blocks(&ids, IMG));
        assert_eq!(
            mrope_positions_multi(&ids, &[IMG], &grids),
            mrope_positions(&ids, IMG, &grids)
        );
        let (pt, ph, pw) = mrope_positions_multi(&ids, &[IMG], &grids);
        assert_eq!(pt.len(), ids.len());
        assert_ne!(ph, pt, "an image block must move the H axis off the T ramp");
        assert_ne!(pw, pt);
    }

    #[test]
    fn video_pad_blocks_consume_grids_in_sequence_order() {
        let grids = [[1, 4, 4], [1, 2, 4]];
        let ids = [7u32, IMG, IMG, IMG, IMG, VID, VID, 7];
        let (pt, ph, pw) = mrope_positions_multi(&ids, &[IMG, VID], &grids);
        assert_eq!(pt.len(), ids.len());
        assert_eq!(pt, vec![0, 1, 1, 1, 1, 3, 3, 5]);
        assert_eq!(ph, vec![0, 1, 1, 2, 2, 3, 3, 5]);
        assert_eq!(pw, vec![0, 1, 2, 1, 2, 3, 4, 5]);

        let (image_only, _, _) = mrope_positions_multi(&ids, &[IMG], &grids);
        assert_ne!(image_only, pt);
    }
}
