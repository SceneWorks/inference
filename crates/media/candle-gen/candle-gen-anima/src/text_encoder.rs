//! Anima's source text encoder — **Qwen3-0.6B base** (`Qwen3Model`), backed by the shared
//! [`candle_llm::CausalLm`] decoder and [`candle_llm::TapPolicy::final_hidden`]. Anima consumes
//! the model's **`last_hidden_state`** (the last decoder layer AFTER the final `norm`), which is
//! then mask-multiplied (in the pipeline) and fed to the `AnimaTextConditioner` as
//! `source_hidden_states`.
//!
//! ## Masking
//! Qwen3 is a causal decoder LM; the encoder runs a **causal** mask. Anima is batch-1 with
//! `padding="longest"` (no pad tokens in a real prompt), so the reference's causal+padding mask
//! equals a pure causal mask here; the padding of the single empty-uncond token is applied by the
//! pipeline's post-encoder mask-multiply (which also avoids the fully-masked-row NaN a
//! padding-in-the-softmax would produce).

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::{CandleError, Result};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{Architecture, CausalLm, EncoderLoadOptions, ModelConfig, TapPolicy};

use crate::config::Qwen3Config;

fn from_llm(e: candle_llm::Error) -> CandleError {
    match e {
        candle_llm::Error::Candle(c) => CandleError::Candle(c),
        candle_llm::Error::Unsupported(m) => CandleError::Unsupported(m),
        candle_llm::Error::Canceled => CandleError::Canceled,
        other => CandleError::Msg(format!("anima text encoder: {other}")),
    }
}

/// The Qwen3-0.6B text tower (token embed → 28 pre-norm decoder layers → final RMSNorm), backed by
/// [`candle_llm::CausalLm`].
pub struct AnimaQwen3 {
    lm: CausalLm,
}

impl AnimaQwen3 {
    /// `vb` is a VarBuilder rooted at the Qwen3 model (`"model"` for `model.embed_tokens.*`).
    pub fn new(vb: &VarBuilder, cfg: &Qwen3Config) -> Result<Self> {
        let mut tensors = HashMap::new();
        let mut native = HashMap::new();
        let insert = |tensors: &mut HashMap<String, Tensor>, rel: &str| -> Result<()> {
            let t = vb.get_unchecked(rel)?;
            tensors.insert(format!("model.{rel}"), t);
            Ok(())
        };
        insert(&mut tensors, "embed_tokens.weight")?;
        insert(&mut tensors, "norm.weight")?;
        let mut intermediate_size = cfg.hidden_size * 3;
        for i in 0..cfg.n_layers {
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                insert(&mut tensors, &format!("layers.{i}.{norm}"))?;
            }
            for proj in [
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                let rel = format!("layers.{i}.{proj}");
                let full = format!("model.{rel}");
                if let Some(op) = vb.native_linear_weight(&rel)? {
                    if i == 0 && proj == "mlp.gate_proj.weight" {
                        intermediate_size = op.dims().0;
                    }
                    native.insert(full, op);
                } else {
                    let t = vb.get_unchecked(&rel)?;
                    if i == 0 && proj == "mlp.gate_proj.weight" {
                        intermediate_size = t.dim(0)?;
                    }
                    tensors.insert(full, t);
                }
            }
        }
        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size as i32,
            intermediate_size: intermediate_size as i32,
            num_layers: cfg.n_layers,
            num_heads: cfg.n_heads as i32,
            num_kv_heads: cfg.n_kv_heads as i32,
            head_dim: cfg.head_dim as i32,
            vocab_size: cfg.vocab_size as i32,
            rms_norm_eps: cfg.rms_norm_eps as f32,
            rope_theta: cfg.rope_theta as f32,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            uniform_sliding: None,
            gemma4: None,
            stored_overrides: Default::default(),
        };
        let policy = TapPolicy::final_hidden();
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.n_layers)
            .map_err(|e| CandleError::Msg(format!("anima text encoder: {e}")))?
            .with_weight_prefix("model");
        let weights = LlmWeights::from_map_with_native(tensors, native, vb.device().clone());
        let lm = CausalLm::from_weights_on_device_with_options(
            &weights,
            "model",
            model_cfg,
            None,
            vb.dtype(),
            vb.device(),
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self { lm })
    }

    /// `input_ids`: `[B, S]` **U32** token ids. Returns the **last_hidden_state** `[B, S, hidden]`
    /// (the last decoder layer AFTER the final norm). `dtype` is the tower compute dtype (bf16 in
    /// production, f32 for CPU parity). Attention is causal; padding is applied by the pipeline's
    /// mask-multiply.
    pub fn forward(&self, input_ids: &Tensor, dtype: DType) -> Result<Tensor> {
        let policy = TapPolicy::final_hidden();
        let out = self
            .lm
            .encode_taps(input_ids, AttnMask::Causal, &policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?;
        if out.dtype() != dtype {
            Ok(out.to_dtype(dtype)?)
        } else {
            Ok(out)
        }
    }
}
