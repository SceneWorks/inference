//! Qwen-Image's **Qwen2.5-VL** text encoder (text path), backed by [`candle_llm::CausalLm`] +
//! [`candle_llm::TapPolicy`]. Port of `mlx-gen-qwen-image`'s `text_encoder/`.
//!
//! A 28-layer decoder-only LM (hidden 3584, GQA 28q/4kv, head_dim 128) whose **last layer's
//! normed** hidden state — with the leading **34** template tokens dropped — is the transformer's
//! `prompt_embeds` (width = `joint_attention_dim` = 3584).
//!
//! vs the FLUX.2 Qwen3 encoder: **q/k/v have biases** (o_proj does not), there is **no per-head q/k
//! RMSNorm**, RoPE is **half-split (NeoX)** (θ=1e6), and the final `model.norm` IS applied. Runs in
//! **f32** (the fork rounds only the final embeds to bf16); the LM prefix is `model.`.

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Error as CandleCoreError, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_llm::config::{Architecture, ModelConfig};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, TapCombine, TapMaskMode, TapPolicy, TapPositions,
};

use crate::config::TextEncoderConfig;

fn from_llm(e: candle_llm::Error) -> CandleCoreError {
    match e {
        candle_llm::Error::Candle(c) => c,
        other => CandleCoreError::Msg(format!("qwen text encoder: {other}")),
    }
}

fn to_llm_config(cfg: &TextEncoderConfig) -> ModelConfig {
    ModelConfig {
        hidden_size: cfg.hidden_size as i32,
        intermediate_size: cfg.intermediate_size as i32,
        num_layers: cfg.n_layers,
        num_heads: cfg.n_heads as i32,
        num_kv_heads: cfg.n_kv_heads as i32,
        head_dim: cfg.head_dim as i32,
        vocab_size: cfg.vocab_size as i32,
        rms_norm_eps: cfg.rms_norm_eps as f32,
        rope_theta: cfg.rope_theta,
        rope_scaling: None,
        tie_word_embeddings: false,
        architecture: Architecture::Qwen25Vl,
        max_position_embeddings: cfg.max_length as i32,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section: Some([16, 24, 24]),
        gemma4: None,
    }
}

/// The Qwen-Image Qwen2.5-VL text encoder.
pub struct QwenTextEncoder {
    lm: CausalLm,
    drop_idx: usize,
}

impl QwenTextEncoder {
    /// Build under the `model.*` prefix.
    pub fn new(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let model = vb.pp("model");
        // Multi-modal guard (sc-9415): the Qwen-Image MLX tiers keep the whole Qwen2.5-VL **language
        // model dense bf16** (the convert job packs only the DiT; the q4/q8 TE index carries 0
        // `.scales` across all 729 keys, incl. `model.embed_tokens` and every `model.layers.*`). This
        // loader reads those weights as f32. If a future tier ever packed the LM, its u32 codes /
        // embedding table would be silently read as bf16 garbage — so error loudly on an unexpected
        // `.scales` sibling (a representative attn projection + the token embedding) rather than render
        // noise.
        crate::quant::guard_dense(&model, "layers.0.self_attn.q_proj")?;
        crate::quant::guard_dense(&model, "embed_tokens")?;

        let device = vb.device().clone();
        let h = cfg.hidden_size;
        let (nh, nkv, hd) = (cfg.n_heads, cfg.n_kv_heads, cfg.head_dim);
        let inter = cfg.intermediate_size;
        let mut map = HashMap::with_capacity(cfg.n_layers * 12 + 2);
        let mut insert_f32 = |key: String, t: Tensor| -> Result<()> {
            map.insert(key, t.to_dtype(DType::F32)?);
            Ok(())
        };

        insert_f32(
            "model.embed_tokens.weight".into(),
            model.get((cfg.vocab_size, h), "embed_tokens.weight")?,
        )?;
        insert_f32("model.norm.weight".into(), model.get((h,), "norm.weight")?)?;

        let vb_layers = model.pp("layers");
        for i in 0..cfg.n_layers {
            let lb = vb_layers.pp(i);
            let p = format!("model.layers.{i}");
            insert_f32(
                format!("{p}.input_layernorm.weight"),
                lb.get((h,), "input_layernorm.weight")?,
            )?;
            insert_f32(
                format!("{p}.post_attention_layernorm.weight"),
                lb.get((h,), "post_attention_layernorm.weight")?,
            )?;
            let attn = lb.pp("self_attn");
            insert_f32(
                format!("{p}.self_attn.q_proj.weight"),
                attn.get((nh * hd, h), "q_proj.weight")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.q_proj.bias"),
                attn.get((nh * hd,), "q_proj.bias")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.k_proj.weight"),
                attn.get((nkv * hd, h), "k_proj.weight")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.k_proj.bias"),
                attn.get((nkv * hd,), "k_proj.bias")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.v_proj.weight"),
                attn.get((nkv * hd, h), "v_proj.weight")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.v_proj.bias"),
                attn.get((nkv * hd,), "v_proj.bias")?,
            )?;
            insert_f32(
                format!("{p}.self_attn.o_proj.weight"),
                attn.get((h, nh * hd), "o_proj.weight")?,
            )?;
            let mlp = lb.pp("mlp");
            insert_f32(
                format!("{p}.mlp.gate_proj.weight"),
                mlp.get((inter, h), "gate_proj.weight")?,
            )?;
            insert_f32(
                format!("{p}.mlp.up_proj.weight"),
                mlp.get((inter, h), "up_proj.weight")?,
            )?;
            insert_f32(
                format!("{p}.mlp.down_proj.weight"),
                mlp.get((h, inter), "down_proj.weight")?,
            )?;
        }

        let llm_w = LlmWeights::from_map(map, device.clone());
        let options = EncoderLoadOptions::encoder_only().with_weight_prefix("model");
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_w,
            "model",
            to_llm_config(cfg),
            None,
            DType::F32,
            &device,
            &options,
        )
        .map_err(from_llm)?;

        Ok(Self {
            lm,
            drop_idx: cfg.prompt_drop_idx,
        })
    }

    /// Token embeddings `[b, s, hidden]` (f32) — the LM-stack input, and the seam where the
    /// Qwen-Image-Edit vision-language encoder splices vision embeds (sc-5487).
    pub fn embed(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.lm
            .embed(input_ids)
            .map_err(from_llm)?
            .to_dtype(DType::F32)
    }

    /// Run the 28 LM layers + final RMSNorm over pre-embedded hidden states `[b, s, hidden]` with
    /// optional leading template-token drop (`drop_prefix`).
    pub(crate) fn encode_from_embeds_drop(
        &self,
        embeds: &Tensor,
        drop_prefix: usize,
    ) -> Result<Tensor> {
        let policy = TapPolicy::final_hidden()
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::Causal)
            .with_drop_prefix(drop_prefix);
        let output = self
            .lm
            .encode_taps_from_embeds(
                embeds,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Causal,
                None,
                None,
                &policy,
            )
            .and_then(|out| out.into_single())
            .map_err(from_llm)?;
        crate::observe_component_precision("text_encoder", output.device(), output.dtype());
        Ok(output)
    }

    /// Run the 28 LM layers + final RMSNorm over pre-embedded hidden states `[b, s, hidden]`,
    /// returning the last layer's **normed** hidden state `[b, s, hidden]` (no template-token drop).
    /// Single-prompt causal attention (no padding). The text path
    /// ([`prompt_embeds`](Self::prompt_embeds)) and the VL edit path share this body.
    pub fn forward_from_embeds(&self, embeds: &Tensor) -> Result<Tensor> {
        self.encode_from_embeds_drop(embeds, 0)
    }

    /// `input_ids` `[1, S]` → `prompt_embeds` `[1, S − drop_idx, 3584]` (f32): the last layer's normed
    /// hidden state with the leading `drop_idx` (=34) template tokens dropped. Single-prompt causal
    /// attention (no padding).
    pub fn prompt_embeds(&self, input_ids: &Tensor) -> Result<Tensor> {
        let embeds = self.embed(input_ids)?;
        self.encode_from_embeds_drop(&embeds, self.drop_idx)
    }
}
