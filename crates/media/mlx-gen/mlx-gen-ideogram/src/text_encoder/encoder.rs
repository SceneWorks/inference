//! Full Qwen3-VL text encoder: token embedding → up to 36 pre-norm decoder layers via the shared
//! [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`], collecting the OUTPUTS of the layers at
//! [`crate::config::EXTRACTED_LAYERS`] (`0,3,…,33,35` — 0-based block indices), interleaved into
//! the `13·4096 = 53248`-wide features the DiT's `llm_cond_proj` consumes.

use mlx_rs::Array;

use mlx_gen::nn::build_mask;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::Architecture;
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::QuantSpec;
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine, TapMaskMode, TapPolicy,
};

use crate::config::{Ideogram4TextEncoderConfig, EXTRACTED_LAYERS};

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("ideogram text encoder: {other}")),
    }
}

pub struct Ideogram4TextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
}

impl Ideogram4TextEncoder {
    /// Load from the converted `text_encoder` weights under `prefix` (`"language_model"`):
    /// `{prefix}.embed_tokens.weight`, `{prefix}.layers.{i}.…`. The final `{prefix}.norm.weight`
    /// is intentionally not loaded — Ideogram uses the raw (pre-final-norm) intermediate states.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &Ideogram4TextEncoderConfig,
    ) -> Result<Self> {
        Self::from_weights_with_precision(w, prefix, cfg, ComputePrecision::F32)
    }

    pub(crate) fn from_weights_with_precision(
        w: &Weights,
        prefix: &str,
        cfg: &Ideogram4TextEncoderConfig,
        precision: ComputePrecision,
    ) -> Result<Self> {
        let policy = TapPolicy::blocks(EXTRACTED_LAYERS.to_vec())
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::InterleaveLastDim)
            .with_mask_mode(TapMaskMode::CausalWithPadding);
        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size: cfg.intermediate_size,
            num_layers: cfg.num_layers as usize,
            num_heads: cfg.num_heads,
            num_kv_heads: cfg.num_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3Vl,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: Some(cfg.mrope_section),
            uniform_sliding: None,
            gemma4: None,
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        };
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers as usize)
            .map_err(|e| Error::Msg(format!("ideogram te: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(precision);
        let prefix_dot = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let llm_weights = w
            .select_renamed(|k| {
                if prefix_dot.is_empty() || k.starts_with(&prefix_dot) {
                    Some(k.to_string())
                } else {
                    None
                }
            })
            .into_language_weights();
        let lm =
            CausalLm::from_weights_with_options(&llm_weights, prefix, model_cfg, None, &options)
                .map_err(from_llm)?;
        Ok(Self { lm, policy })
    }

    /// Quantize the token-embedding table + every decoder-layer projection in place (group-wise
    /// affine Q4/Q8). `cast_to_bf16=true` for the embedding matches the FLUX.2 Qwen3 TE path; the
    /// per-layer norms stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.lm
            .quantize_in_place(
                QuantSpec {
                    group_size: 64,
                    bits,
                    grid: Default::default(),
                },
                true,
                true,
            )
            .map_err(from_llm)
    }

    /// `input_ids` / `attention_mask`: `[b, s]` int32. Returns the interleaved hidden states
    /// `[b, s, 13·hidden]` (f32) — Ideogram's `llm` features. The final norm is never applied; only
    /// layers up to `max(out_layers)` are run (later layers cannot influence the result).
    pub fn prompt_embeds(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        // MLX SDPA requires the additive mask to promote to the query dtype.
        let mask = build_mask(attention_mask, b, s)?.as_dtype(self.lm.compute_dtype())?;
        self.lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &self.policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)
    }
}
