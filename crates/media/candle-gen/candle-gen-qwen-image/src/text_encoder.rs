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
use std::sync::Arc;

use candle_gen::candle_core::{DType, Error as CandleCoreError, Result, Tensor};
use candle_gen::candle_nn::linear::NativeLinearWeight;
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
        uniform_sliding: None,
        gemma4: None,
        stored_overrides: Default::default(),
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
        let mut native: HashMap<String, Arc<dyn NativeLinearWeight>> = HashMap::new();
        let insert_f32 =
            |map: &mut HashMap<String, Tensor>, key: String, t: Tensor| -> Result<()> {
                map.insert(key, t.to_dtype(DType::F32)?);
                Ok(())
            };
        let collect_proj = |map: &mut HashMap<String, Tensor>,
                            native: &mut HashMap<String, Arc<dyn NativeLinearWeight>>,
                            vb_proj: &VarBuilder<'_>,
                            key: String,
                            shape: (usize, usize)|
         -> Result<()> {
            if let Some(op) = vb_proj.native_linear_weight_with_shape("weight", Some(shape))? {
                native.insert(key, op);
                return Ok(());
            }
            map.insert(key, vb_proj.get(shape, "weight")?.to_dtype(DType::F32)?);
            Ok(())
        };

        insert_f32(
            &mut map,
            "model.embed_tokens.weight".into(),
            model.get((cfg.vocab_size, h), "embed_tokens.weight")?,
        )?;
        insert_f32(
            &mut map,
            "model.norm.weight".into(),
            model.get((h,), "norm.weight")?,
        )?;

        let vb_layers = model.pp("layers");
        for i in 0..cfg.n_layers {
            let lb = vb_layers.pp(i);
            let p = format!("model.layers.{i}");
            insert_f32(
                &mut map,
                format!("{p}.input_layernorm.weight"),
                lb.get((h,), "input_layernorm.weight")?,
            )?;
            insert_f32(
                &mut map,
                format!("{p}.post_attention_layernorm.weight"),
                lb.get((h,), "post_attention_layernorm.weight")?,
            )?;
            let attn = lb.pp("self_attn");
            collect_proj(
                &mut map,
                &mut native,
                &attn.pp("q_proj"),
                format!("{p}.self_attn.q_proj.weight"),
                (nh * hd, h),
            )?;
            insert_f32(
                &mut map,
                format!("{p}.self_attn.q_proj.bias"),
                attn.get((nh * hd,), "q_proj.bias")?,
            )?;
            collect_proj(
                &mut map,
                &mut native,
                &attn.pp("k_proj"),
                format!("{p}.self_attn.k_proj.weight"),
                (nkv * hd, h),
            )?;
            insert_f32(
                &mut map,
                format!("{p}.self_attn.k_proj.bias"),
                attn.get((nkv * hd,), "k_proj.bias")?,
            )?;
            collect_proj(
                &mut map,
                &mut native,
                &attn.pp("v_proj"),
                format!("{p}.self_attn.v_proj.weight"),
                (nkv * hd, h),
            )?;
            insert_f32(
                &mut map,
                format!("{p}.self_attn.v_proj.bias"),
                attn.get((nkv * hd,), "v_proj.bias")?,
            )?;
            collect_proj(
                &mut map,
                &mut native,
                &attn.pp("o_proj"),
                format!("{p}.self_attn.o_proj.weight"),
                (h, nh * hd),
            )?;
            let mlp = lb.pp("mlp");
            collect_proj(
                &mut map,
                &mut native,
                &mlp.pp("gate_proj"),
                format!("{p}.mlp.gate_proj.weight"),
                (inter, h),
            )?;
            collect_proj(
                &mut map,
                &mut native,
                &mlp.pp("up_proj"),
                format!("{p}.mlp.up_proj.weight"),
                (inter, h),
            )?;
            collect_proj(
                &mut map,
                &mut native,
                &mlp.pp("down_proj"),
                format!("{p}.mlp.down_proj.weight"),
                (h, inter),
            )?;
        }

        let llm_w = LlmWeights::from_map_with_native(map, native, device.clone());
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_projections_construct_without_dense_coefficient_reads() -> Result<()> {
        use candle_gen::candle_core::{Device, Shape};
        use candle_gen::candle_nn::var_builder::SimpleBackend;
        use candle_gen::candle_nn::Init;

        struct RefusingDenseNative {
            dims: (usize, usize),
            device: Device,
        }

        impl NativeLinearWeight for RefusingDenseNative {
            fn forward(&self, _x: &Tensor, _bias: Option<&Tensor>) -> Result<Tensor> {
                unreachable!("constructor-only test never executes forward")
            }
            fn dense_weight(&self) -> Result<Tensor> {
                panic!("native Qwen-Image projection must not materialize dense_weight");
            }
            fn compute_dtype(&self) -> DType {
                DType::F32
            }
            fn format_id(&self) -> &'static str {
                "fp8-e4m3-scalar-v1"
            }
            fn resident_bytes(&self) -> u64 {
                (self.dims.0 * self.dims.1) as u64
            }
            fn dims(&self) -> (usize, usize) {
                self.dims
            }
            fn device(&self) -> &Device {
                &self.device
            }
        }

        struct NativeOnlyBackend {
            dense: HashMap<String, Tensor>,
            native: HashMap<String, Arc<RefusingDenseNative>>,
        }

        impl SimpleBackend for NativeOnlyBackend {
            fn get(
                &self,
                _s: Shape,
                name: &str,
                _h: Init,
                dtype: DType,
                dev: &Device,
            ) -> Result<Tensor> {
                self.get_unchecked(name, dtype, dev)
            }
            fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
                assert!(
                    !self.native.contains_key(name),
                    "native Qwen-Image projection `{name}` bypassed native_linear_weight_with_shape"
                );
                let t = self
                    .dense
                    .get(name)
                    .ok_or_else(|| CandleCoreError::Msg(format!("missing {name}")))?;
                t.to_dtype(dtype)?.to_device(dev)
            }
            fn native_linear_weight(
                &self,
                name: &str,
                shape: Option<(usize, usize)>,
                _dtype: DType,
                _dev: &Device,
            ) -> Result<Option<Arc<dyn NativeLinearWeight>>> {
                Ok(self.native.get(name).map(|op| {
                    if let Some(expected) = shape {
                        assert_eq!(op.dims, expected);
                    }
                    Arc::clone(op) as Arc<dyn NativeLinearWeight>
                }))
            }
            fn contains_tensor(&self, name: &str) -> bool {
                self.dense.contains_key(name) || self.native.contains_key(name)
            }
        }

        let cfg = TextEncoderConfig {
            vocab_size: 16,
            hidden_size: 8,
            intermediate_size: 16,
            n_layers: 1,
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            prompt_drop_idx: 1,
            max_length: 64,
            pad_token_id: 0,
        };
        let dev = Device::Cpu;
        let (h, nh, nkv, hd, inter) = (
            cfg.hidden_size,
            cfg.n_heads,
            cfg.n_kv_heads,
            cfg.head_dim,
            cfg.intermediate_size,
        );
        let mut dense = HashMap::new();
        let mut native = HashMap::new();
        dense.insert(
            "model.embed_tokens.weight".to_string(),
            Tensor::zeros((cfg.vocab_size, h), DType::F32, &dev)?,
        );
        dense.insert(
            "model.norm.weight".to_string(),
            Tensor::ones(h, DType::F32, &dev)?,
        );
        dense.insert(
            "model.layers.0.input_layernorm.weight".to_string(),
            Tensor::ones(h, DType::F32, &dev)?,
        );
        dense.insert(
            "model.layers.0.post_attention_layernorm.weight".to_string(),
            Tensor::ones(h, DType::F32, &dev)?,
        );
        dense.insert(
            "model.layers.0.self_attn.q_proj.bias".to_string(),
            Tensor::zeros(nh * hd, DType::F32, &dev)?,
        );
        dense.insert(
            "model.layers.0.self_attn.k_proj.bias".to_string(),
            Tensor::zeros(nkv * hd, DType::F32, &dev)?,
        );
        dense.insert(
            "model.layers.0.self_attn.v_proj.bias".to_string(),
            Tensor::zeros(nkv * hd, DType::F32, &dev)?,
        );
        for (proj, dims) in [
            ("self_attn.q_proj", (nh * hd, h)),
            ("self_attn.k_proj", (nkv * hd, h)),
            ("self_attn.v_proj", (nkv * hd, h)),
            ("self_attn.o_proj", (h, nh * hd)),
            ("mlp.gate_proj", (inter, h)),
            ("mlp.up_proj", (inter, h)),
            ("mlp.down_proj", (h, inter)),
        ] {
            native.insert(
                format!("model.layers.0.{proj}.weight"),
                Arc::new(RefusingDenseNative {
                    dims,
                    device: dev.clone(),
                }),
            );
        }

        let vb = VarBuilder::from_backend(
            Box::new(NativeOnlyBackend { dense, native }),
            DType::F32,
            dev,
        );
        let enc = QwenTextEncoder::new(&cfg, vb)?;
        let census = enc.lm.weight_census().projections;
        assert_eq!(census.fp8_e4m3.count, 7);
        assert_eq!(census.dense.count, 0);
        Ok(())
    }
}
