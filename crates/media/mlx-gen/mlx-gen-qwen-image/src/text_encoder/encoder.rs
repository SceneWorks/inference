//! Full Qwen2.5-VL text encoder: token embedding → 28 pre-norm decoder layers → final RMSNorm,
//! delegated to [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`].
//! `encode` applies the fork's prompt post-processing (drop the leading system-prompt tokens).

use mlx_rs::Array;

use mlx_gen::nn::build_mask;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::{Architecture, ModelConfig};
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, TapCombine, TapMaskMode, TapPolicy, TapPositions,
};

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        mlx_llm::Error::Io(e) => Error::Io(e),
        mlx_llm::Error::IncoherentLoad {
            name,
            bytes,
            cpu,
            gpu,
            attempts,
        } => Error::IncoherentLoad {
            name,
            bytes,
            cpu,
            gpu,
            attempts,
        },
        other => Error::Msg(format!("qwen text encoder: {other}")),
    }
}

/// Qwen2.5-VL LM dimensions (the `text_encoder` of `Qwen/Qwen-Image`).
pub struct QwenTextEncoderConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub n_layers: usize,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
    /// Tokens to drop from the front of the prompt (the chat-template system prefix).
    pub prompt_drop_idx: i32,
}

impl QwenTextEncoderConfig {
    pub fn qwen_image() -> Self {
        Self {
            vocab_size: 152064,
            hidden_size: 3584,
            n_layers: 28,
            n_heads: 28,
            n_kv_heads: 4,
            head_dim: 128,
            intermediate_size: 18944,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
            prompt_drop_idx: 34,
        }
    }

    fn to_llm_config(&self) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_layers: self.n_layers,
            num_heads: self.n_heads,
            num_kv_heads: self.n_kv_heads,
            head_dim: self.head_dim,
            vocab_size: self.vocab_size,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen25Vl,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: Some([16, 24, 24]),
            uniform_sliding: None,
            gemma4: None,
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        }
    }
}

pub struct QwenTextEncoder {
    lm: CausalLm,
    drop_idx: i32,
}

impl QwenTextEncoder {
    /// Loads from the fork's internal tree under `prefix` (`"model"` / `"encoder"`):
    /// `{prefix}.embed_tokens.weight`, `{prefix}.layers.{i}.…`, `{prefix}.norm.weight`.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &QwenTextEncoderConfig) -> Result<Self> {
        let trimmed = prefix.trim_end_matches('.');
        let dot_prefix = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}.")
        };
        let selected = w.select_renamed(|key| {
            if dot_prefix.is_empty() {
                (!key.starts_with("visual.")).then(|| key.to_owned())
            } else {
                key.starts_with(&dot_prefix).then(|| key.to_owned())
            }
        });
        let llm_w = selected.into_language_weights();
        let options = EncoderLoadOptions::encoder_only()
            .with_weight_prefix(trimmed)
            .with_compute_precision(ComputePrecision::F32);
        let lm = CausalLm::from_weights_with_options(
            &llm_w,
            trimmed,
            cfg.to_llm_config(),
            None,
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self {
            lm,
            drop_idx: cfg.prompt_drop_idx,
        })
    }

    /// Token embedding (f32): `input_ids` `[b, s]` int32 → `[b, s, hidden]`. Exposed so the VL
    /// encoder can splice vision embeds into the stream before running the layers.
    pub fn embed(&self, input_ids: &Array) -> Result<Array> {
        self.lm.embed(input_ids).map_err(from_llm)
    }

    /// Run the decoder stack (RoPE + 28 layers + final RMSNorm) over pre-embedded `[b, s, hidden]`
    /// hidden states, optionally dropping `drop_prefix` leading template tokens via `TapPolicy`.
    pub(crate) fn encode_from_embeds_drop(
        &self,
        embeds: &Array,
        attention_mask: &Array,
        drop_prefix: usize,
    ) -> Result<Array> {
        let sh = embeds.shape();
        let (b, s) = (sh[0], sh[1]);
        let mask = build_mask(attention_mask, b, s)?;
        let policy = TapPolicy::final_hidden()
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::CausalWithPadding)
            .with_drop_prefix(drop_prefix);
        self.lm
            .encode_taps_from_embeds(
                embeds,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Additive(&mask),
                None,
                None,
                &policy,
            )
            .and_then(|out| out.into_single())
            .map_err(from_llm)
    }

    /// Run the decoder stack (RoPE + 28 layers + final RMSNorm) over pre-embedded `[b, s, hidden]`
    /// hidden states. Shared by [`forward`](Self::forward) and the VL encoder's spliced path.
    pub fn forward_from_embeds(&self, embeds: &Array, attention_mask: &Array) -> Result<Array> {
        self.encode_from_embeds_drop(embeds, attention_mask, 0)
    }

    /// `input_ids` / `attention_mask`: `[b, s]` int32. Returns the final-normed hidden states
    /// `[b, s, hidden]` (f32).
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        self.forward_from_embeds(&self.embed(input_ids)?, attention_mask)
    }

    /// Prompt conditioning: final-normed hidden states with the leading `drop_idx` system-prompt
    /// tokens removed. Assumes a single un-padded sequence per row (the per-prompt pipeline case);
    /// variable-length batch padding is handled at the pipeline level.
    pub fn encode(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let s = input_ids.shape()[1];
        // Dropping the leading `drop_idx` template tokens needs at least that many; a shorter sequence
        // would fail with an empty slice (F-020/L-A).
        if s <= self.drop_idx {
            return Err(Error::Msg(format!(
                "qwen text encoder: prompt has {s} token(s), must exceed the {} dropped template tokens",
                self.drop_idx
            )));
        }
        let embeds = self.embed(input_ids)?;
        self.encode_from_embeds_drop(&embeds, attention_mask, self.drop_idx as usize)
    }
}
