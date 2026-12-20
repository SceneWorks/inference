//! ChatGLM3-6B forward — Kolors' text encoder (sc-3091).
//!
//! Backed by the shared [`mlx_llm::CausalLm`] (`Architecture::ChatGlm3`, `TapPolicy`,
//! `EncoderLoadOptions::encoder_only().with_load_final_norm(false)`).
//!
//! - Half-dim interleaved RoPE (`rotary_dim = 64` of `head_dim = 128`, θ = 10000).
//! - Fused biased `query_key_value`, multi-query attention (32 Q / 2 KV groups), bias-less `dense`.
//! - Plain RMSNorm (eps 1e-5) + pre-norm residual SwiGLU (`dense_h_to_4h` → `dense_4h_to_h`).
//! - Kolors conditioning taps `hidden_states[-2]` (penultimate, layer-26 output) as context and
//!   `hidden_states[-1]` at the last sequence position as pooled — neither final-normed, so
//!   `encoder.final_layernorm` is never loaded.

use mlx_rs::{Array, Dtype};

use mlx_gen::quant::DEFAULT_GROUP_SIZE;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::{Architecture, ModelConfig};
use mlx_llm::models::CausalLm;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::{AttnMask, QuantGrid, QuantSpec};
use mlx_llm::{
    CancelFlag as LlmCancelFlag, EncoderLoadOptions, FinalNormPolicy, TapMaskMode, TapPolicy,
    TapPositions,
};

fn from_llm(err: mlx_llm::Error) -> Error {
    match err {
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(other.to_string()),
    }
}

/// ChatGLM3-6B text config (the Kolors `text_encoder/config.json` values).
#[derive(Clone, Copy, Debug)]
pub struct ChatGlmConfig {
    pub hidden_size: i32,
    pub num_layers: usize,
    /// Query heads (32).
    pub num_heads: i32,
    /// Multi-query KV groups (2). Broadcast to `num_heads` by the GQA-aware SDPA.
    pub num_kv_groups: i32,
    /// Per-head dim (`kv_channels` = 128).
    pub head_dim: i32,
    /// FFN inner width (13696). `dense_h_to_4h` emits `2 ·` this (fused gate+up).
    pub ffn_hidden: i32,
    pub rms_eps: f32,
    /// RoPE base θ (10000).
    pub rope_base: f32,
    /// Rotated head-dim prefix (`kv_channels / 2` = 64); the remaining dims pass through.
    pub rotary_dim: i32,
    pub vocab_size: i32,
}

impl ChatGlmConfig {
    /// The Kolors ChatGLM3-6B values.
    pub fn chatglm3_6b() -> Self {
        Self {
            hidden_size: 4096,
            num_layers: 28,
            num_heads: 32,
            num_kv_groups: 2,
            head_dim: 128,
            ffn_hidden: 13696,
            rms_eps: 1e-5,
            rope_base: 10_000.0,
            rotary_dim: 64,
            vocab_size: 65024,
        }
    }

    fn to_llm_config(self, quant: Option<ChatGlmQuant>) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.ffn_hidden,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_groups,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            rms_norm_eps: self.rms_eps,
            rope_theta: self.rope_base,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::ChatGlm3,
            max_position_embeddings: 32768,
            quantization: quant.map(|q| QuantSpec {
                group_size: q.group,
                bits: q.bits,
                grid: Default::default(),
            }),
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: self.rotary_dim as f32 / self.head_dim as f32,
            mla: None,
            yarn: None,
            mrope_section: None,
            uniform_sliding: None,
            gemma4: None,
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::default(),
        }
    }
}

/// Quantization geometry (group size / bits), consumed by sc-3096. `None` ⇒ the dense default.
#[derive(Clone, Copy, Debug)]
pub struct ChatGlmQuant {
    pub group: i32,
    pub bits: i32,
}

fn is_chatglm_encoder_key(key: &str) -> bool {
    key.starts_with("embedding.word_embeddings.") || key.starts_with("encoder.layers.")
}

fn kolors_tap_policy(num_layers: usize) -> TapPolicy {
    let policy = if num_layers >= 2 {
        TapPolicy::blocks(vec![num_layers - 2, num_layers - 1])
    } else {
        TapPolicy::hidden_states(vec![0, num_layers])
    };
    policy
        .with_final_norm(FinalNormPolicy::None)
        .with_mask_mode(TapMaskMode::Explicit)
}

fn extract_pooled(last: &Array) -> Result<Array> {
    let lsh = last.shape();
    let (b, s, hidden) = (lsh[0], lsh[1], lsh[2]);
    let idx = Array::from_slice(&[s - 1], &[1]);
    last.take_axis(&idx, 1)?
        .reshape(&[b, hidden])
        .map_err(Error::from)
}

/// The ChatGLM3-6B backbone used as the Kolors text encoder.
pub struct ChatGlmModel {
    /// Resident `CausalLm` when not armed for rung-4 streaming (`None` once `arm_block_stream`
    /// releases the lazy `encoder.layers.*` handles).
    lm: Option<CausalLm>,
    cfg: ChatGlmConfig,
    dtype: Dtype,
    quant: Option<ChatGlmQuant>,
    /// Ladder rung 4's `TransformerComponent::TextEncoder` scope (SC-15521): where the 28 GLM
    /// blocks are streamed from, or `None` for a resident load.
    block_stream: Option<crate::residency::GlmBlockStream>,
}

impl ChatGlmModel {
    /// Build from a `Weights` map holding the Kolors `text_encoder` tensors (the
    /// `embedding.word_embeddings.*` / `encoder.layers.{i}.*` layout; `encoder.final_layernorm.*`
    /// is present in the snapshot but unused by Kolors conditioning, so it is not loaded).
    ///
    /// Built lazily (`CausalLm::build_lazy_with_dtypes`) so `KolorsTextEncoder`
    /// can materialize only `embedding.word_embeddings.*` on rung-4 streamed loads before calling
    /// [`Self::arm_block_stream`].
    pub fn from_weights(
        w: &Weights,
        cfg: ChatGlmConfig,
        quant: Option<ChatGlmQuant>,
        dtype: Dtype,
    ) -> Result<Self> {
        let scoped = w.select_renamed(|k| is_chatglm_encoder_key(k).then(|| k.to_owned()));
        let llm_w = scoped.into_language_weights();
        let model_cfg = cfg.to_llm_config(quant);
        let opts = EncoderLoadOptions::encoder_only().with_load_final_norm(false);
        let lm = CausalLm::build_lazy_with_dtypes(&llm_w, "", model_cfg, None, dtype, dtype, &opts)
            .map_err(from_llm)?;

        Ok(Self {
            lm: Some(lm),
            cfg,
            dtype,
            quant,
            block_stream: None,
        })
    }

    /// Load-time quantize the encoder to Q4/Q8 (the memory driver — the 28 GLM blocks dominate the
    /// 6B footprint). Quantizes every block projection (fused `query_key_value` + `dense` + the
    /// two MLP linears); the token embedding stays dense. Idempotent.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let spec = QuantSpec {
            group_size: DEFAULT_GROUP_SIZE,
            bits,
            grid: QuantGrid::Computed,
        };
        if let Some(ref mut lm) = self.lm {
            lm.quantize_in_place(spec, false, false).map_err(from_llm)?;
        }
        if let Some(ref mut stream) = self.block_stream {
            stream.set_quant_bits(Some(bits));
        }
        Ok(())
    }

    /// Run the encoder, returning the **`num_layers + 1` (29)** hidden states the reference
    /// `all_hidden_states` exposes: `[embedding, out(layer 0), …, out(layer 27)]`, each
    /// `[B,S,hidden]`, the last entry **pre**-`final_layernorm`.
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Vec<Array>> {
        self.forward_with_positions(input_ids, attention_mask, None)
    }

    /// Like [`forward`](Self::forward) but with explicit RoPE `position_ids` `[B, S]` (i32).
    /// Kolors passes the tokenizer's left-padded `position_ids` (pad slots 0, real tokens
    /// 0..L-1); `None` falls back to a `0..S` arange.
    pub fn forward_with_positions(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        position_ids: Option<&Array>,
    ) -> Result<Vec<Array>> {
        let lm = self.resident_lm()?;
        let (mask, positions) = self.prepare_inputs(input_ids, attention_mask, position_ids)?;
        let policy = TapPolicy::all_hidden_states()
            .with_final_norm(FinalNormPolicy::None)
            .with_mask_mode(TapMaskMode::Explicit);
        let embeds = lm.embed(input_ids).map_err(from_llm)?;
        let tap_pos = match positions.as_deref() {
            Some(pos) => TapPositions::Explicit(pos),
            None => TapPositions::Contiguous { offset: 0 },
        };
        lm.encode_taps_from_embeds(
            &embeds,
            tap_pos,
            AttnMask::Additive(&mask),
            None,
            None,
            &policy,
        )
        .map_err(from_llm)?
        .into_list()
        .map_err(from_llm)
    }

    /// Arm ladder rung 4's `TransformerComponent::TextEncoder` scope (SC-15521): record where the
    /// 28 GLM blocks can be streamed from and release the lazy resident `CausalLm` handles.
    pub fn arm_block_stream(&mut self, source: &mlx_gen::WeightsSource, quant_bits: Option<i32>) {
        self.block_stream = Some(crate::residency::GlmBlockStream::new(
            source.clone(),
            self.cfg.num_layers,
            self.dtype,
            quant_bits,
        ));
        self.lm = None;
    }

    /// Whether rung 4's text-encoder scope can execute on this encoder.
    pub fn can_stream_blocks(&self) -> bool {
        self.block_stream.is_some()
    }

    /// The windowed twin of [`encode_prompt`](Self::encode_prompt): the same conditioning, with at
    /// most `window` consecutive GLM blocks materialized at once via `mlx-llm`'s sequential
    /// residency stack.
    pub fn encode_prompt_windowed(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        position_ids: Option<&Array>,
        window: usize,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<(Array, Array)> {
        if window == 0 {
            return Err(Error::Msg(
                "kolors chatglm3: transformer window must be at least 1".to_owned(),
            ));
        }
        let stream = self.block_stream.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "kolors chatglm3: a transformer window was planned for a text encoder with no \
                 re-openable block stream; the TextEncoder scope needs a DeferredMaterialization \
                 load over a snapshot directory"
                    .to_owned(),
            )
        })?;
        let (mask, positions) = self.prepare_inputs(input_ids, attention_mask, position_ids)?;
        let model_cfg = self.cfg.to_llm_config(self.quant);
        let opts = EncoderLoadOptions::encoder_only().with_load_final_norm(false);
        let lm = CausalLm::from_source_sequential_with_dtypes(
            stream.llm_source(),
            "",
            model_cfg,
            stream.quant_spec(),
            window,
            stream.dtype(),
            stream.dtype(),
            &opts,
        )
        .map_err(from_llm)?;

        let llm_cancel = LlmCancelFlag::from_arc(cancel.as_arc().clone());
        let policy = kolors_tap_policy(self.cfg.num_layers);
        let embeds = lm.embed(input_ids).map_err(from_llm)?;
        let tap_pos = match positions.as_deref() {
            Some(pos) => TapPositions::Explicit(pos),
            None => TapPositions::Contiguous { offset: 0 },
        };
        let taps = lm
            .encode_taps_from_embeds(
                &embeds,
                tap_pos,
                AttnMask::Additive(&mask),
                None,
                Some(&llm_cancel),
                &policy,
            )
            .map_err(from_llm)?
            .into_list()
            .map_err(from_llm)?;
        let pooled = extract_pooled(&taps[1])?;
        Ok((taps[0].clone(), pooled))
    }

    /// Extract Kolors conditioning: `(context, pooled)`. `context` = `hidden_states[-2]`
    /// `[B,S,hidden]` (penultimate layer); `pooled` = `hidden_states[-1]` at the **last sequence
    /// position** `[B,hidden]`. `position_ids` is the tokenizer's left-padded RoPE positions
    /// (`None` ⇒ `0..S` arange).
    pub fn encode_prompt(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        position_ids: Option<&Array>,
    ) -> Result<(Array, Array)> {
        if let Some(stream) = &self.block_stream {
            return self.encode_prompt_windowed(
                input_ids,
                attention_mask,
                position_ids,
                stream.n_blocks(),
                &mlx_gen::CancelFlag::default(),
            );
        }
        let lm = self.resident_lm()?;
        let (mask, positions) = self.prepare_inputs(input_ids, attention_mask, position_ids)?;
        let policy = kolors_tap_policy(self.cfg.num_layers);
        let embeds = lm.embed(input_ids).map_err(from_llm)?;
        let tap_pos = match positions.as_deref() {
            Some(pos) => TapPositions::Explicit(pos),
            None => TapPositions::Contiguous { offset: 0 },
        };
        let taps = lm
            .encode_taps_from_embeds(
                &embeds,
                tap_pos,
                AttnMask::Additive(&mask),
                None,
                None,
                &policy,
            )
            .map_err(from_llm)?
            .into_list()
            .map_err(from_llm)?;
        let pooled = extract_pooled(&taps[1])?;
        Ok((taps[0].clone(), pooled))
    }

    fn resident_lm(&self) -> Result<&CausalLm> {
        self.lm.as_ref().ok_or_else(|| {
            Error::Unsupported(
                "kolors chatglm3: resident stack was released for block streaming; call \
                 encode_prompt / encode_prompt_windowed"
                    .to_owned(),
            )
        })
    }

    fn prepare_inputs(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        position_ids: Option<&Array>,
    ) -> Result<(Array, Option<Vec<i32>>)> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        if position_ids.is_some() && b != 1 {
            return Err(Error::Msg(format!(
                "kolors chatglm3: per-row position_ids requires batch size 1 (got {b})"
            )));
        }
        let positions = match position_ids {
            Some(p) => Some(
                p.reshape(&[-1])?
                    .as_dtype(Dtype::Int32)?
                    .as_slice::<i32>()
                    .to_vec(),
            ),
            None => None,
        };
        let mask = self.causal_padding_mask(attention_mask, b, s)?;
        Ok((mask, positions))
    }

    /// Additive `(B, 1, S, S)` mask in the compute dtype, mirroring the reference `get_masks`:
    /// a **real** query row `i` (`mask[i]=1`) attends key `j` iff causal (`j ≤ i`) and the key is
    /// not padding (`mask[j]=1`); a **padding** query row (`mask[i]=0`) attends everything.
    fn causal_padding_mask(&self, attention_mask: &Array, b: i32, s: i32) -> Result<Array> {
        let m = attention_mask.reshape(&[-1])?.as_dtype(Dtype::Int32)?;
        let m = m.as_slice::<i32>();
        let (bl, sl) = (b as usize, s as usize);
        if m.len() != bl * sl {
            return Err(Error::Msg(format!(
                "chatglm3 attention mask has {} entries, expected {bl}×{sl}",
                m.len()
            )));
        }
        let data = causal_padding_data(m, bl, sl);
        Array::from_slice(&data, &[b, 1, s, s])
            .as_dtype(self.dtype)
            .map_err(Error::from)
    }
}

/// Flat `[B·S·S]` additive-mask data: for each batch row `bi`, query `i` is masked off key `j`
/// (value `-1e30`) unless that row's own padding allows it. Pulled out of `causal_padding_mask` so
/// the per-row batch logic (F-127) is unit-testable without a loaded encoder. Assumes `m.len()==b*s`.
fn causal_padding_data(m: &[i32], b: usize, s: usize) -> Vec<f32> {
    let neg = -1e30f32;
    let mut data = vec![0f32; b * s * s];
    for bi in 0..b {
        let row = &m[bi * s..(bi + 1) * s];
        for i in 0..s {
            let pad_query = row[i] == 0;
            for j in 0..s {
                let allowed = pad_query || (j <= i && row[j] != 0);
                if !allowed {
                    data[(bi * s + i) * s + j] = neg;
                }
            }
        }
    }
    data
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_gen::quant::packed_bits;
    use mlx_llm::primitives::Projection;

    #[test]
    fn causal_padding_data_uses_per_row_padding() {
        let s = 3;
        let m = [1, 1, 1, /* row 1 */ 0, 1, 1];
        let data = causal_padding_data(&m, 2, s);
        let neg = -1e30f32;
        let at = |bi: usize, i: usize, j: usize| data[(bi * s + i) * s + j];

        assert_eq!(at(0, 0, 1), neg);
        assert_eq!(at(0, 1, 0), 0.0);

        assert_eq!(at(1, 1, 0), neg);
        assert_eq!(at(1, 1, 1), 0.0);
        assert_ne!(at(0, 1, 0), at(1, 1, 0));

        assert_eq!(at(1, 0, 0), 0.0);
        assert_eq!(at(1, 0, 2), 0.0);
        assert_ne!(at(0, 0, 2), at(1, 0, 2));
    }

    fn byte_equal(a: &Array, b: &Array) -> bool {
        a.shape() == b.shape()
            && a.dtype() == b.dtype()
            && mlx_rs::ops::eq(a, b)
                .unwrap()
                .all(None)
                .unwrap()
                .item::<bool>()
    }

    /// sc-9946: the offline turnkey pack (`mlx_rs::ops::quantize`) matches the shared
    /// `mlx_llm::primitives::Projection` load-time quantizer AND round-trips through
    /// `infer_mlx_affine_geometry` + `Projection::from_quantized_with_bias`.
    #[test]
    fn offline_pack_byte_identical_and_packed_detect_round_trips() {
        let w = Array::from_slice(
            &(0..128 * 256).map(|i| (i as f32).sin()).collect::<Vec<_>>(),
            &[128, 256],
        );
        let bias = Array::from_slice(
            &(0..128).map(|i| i as f32 * 0.01).collect::<Vec<_>>(),
            &[128],
        );

        let load_time = Projection::load_with_bias(
            w.as_dtype(Dtype::Bfloat16).unwrap(),
            Some(bias.clone()),
            Some(QuantSpec::q4()),
        )
        .unwrap();
        let Projection::Quantized(ql) = &load_time else {
            panic!("load_with_bias(Some(q4)) must yield Quantized");
        };

        let (q_off, sc_off, qb_off) =
            mlx_rs::ops::quantize(w.as_dtype(Dtype::Bfloat16).unwrap(), DEFAULT_GROUP_SIZE, 4)
                .unwrap();
        let mut lt_arrays = Vec::new();
        load_time.push_arrays(&mut lt_arrays);
        assert!(
            byte_equal(&lt_arrays[0], &q_off),
            "codes differ offline vs load-time"
        );
        assert!(byte_equal(&lt_arrays[1], &sc_off), "scales differ");
        assert!(byte_equal(&lt_arrays[2], &qb_off), "affine biases differ");
        assert_eq!(ql.dequantize_weight().unwrap().shape(), &[128, 256]);

        let bits = packed_bits(&q_off, &sc_off, DEFAULT_GROUP_SIZE).unwrap();
        let spec = QuantSpec {
            group_size: DEFAULT_GROUP_SIZE,
            bits,
            grid: QuantGrid::Computed,
        };
        assert_eq!((spec.group_size, spec.bits), (DEFAULT_GROUP_SIZE, 4));

        let loaded = Projection::from_quantized_with_bias(
            q_off.clone(),
            sc_off,
            qb_off,
            Some(bias),
            spec,
            Dtype::Float32,
        )
        .unwrap();
        assert!(loaded.is_quantized());

        let dense = Projection::load(w, None).unwrap();
        assert!(!dense.is_quantized(), "no quant spec ⇒ dense");
    }
}
