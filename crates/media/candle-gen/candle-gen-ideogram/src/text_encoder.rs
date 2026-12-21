//! Ideogram 4's **Qwen3-VL-8B-Instruct** text encoder (text path only — the vision tower is unused
//! for text-to-image), backed by the shared [`candle_llm::CausalLm`] decoder and
//! [`candle_llm::TapPolicy`] (`TapCombine::InterleaveLastDim`, `FinalNormPolicy::None`,
//! `ComputePrecision::F32`).
//!
//! A 36-layer decoder-only LM whose hidden states at the 13 indices in
//! [`crate::config::EXTRACTED_LAYERS`] (`0,3,…,33,35`) are **interleaved** into the
//! `13·4096 = 53248`-wide features the DiT's `llm_cond_proj` consumes.
//!
//! **Computes in f32** while storing weights compactly (bf16 / packed) via
//! [`ComputePrecision::F32`] (sc-12828): every projection upcasts per matmul (`forward_upcast`)
//! and norms/RoPE/SDPA run in f32, bit-identical to an f32 store at half the resident footprint.

use std::collections::HashMap;
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, Error as CandleCoreError, Result, Tensor};
use candle_gen::candle_nn::linear::NativeLinearWeight;
use candle_gen::candle_nn::VarBuilder;
use candle_llm::core_llm::ComputePrecision;
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    Architecture, CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine,
    TapMaskMode, TapPolicy,
};

use crate::config::Ideogram4TextEncoderConfig;

fn from_llm(e: candle_llm::Error) -> CandleCoreError {
    match e {
        candle_llm::Error::Candle(c) => c,
        other => CandleCoreError::Msg(format!("ideogram text encoder: {other}")),
    }
}

/// Read one projection or embedding from `vb` into `out`/`native`, preserving checkpoint-native
/// projections, stored GGML U8 blocks, and MLX affine U32/scales/biases triples on CPU rather than
/// casting raw codes to float or flattening native operators.
fn collect_vb_weight(
    vb: &VarBuilder,
    rel_base: &str,
    full_base: &str,
    allow_native: bool,
    out: &mut HashMap<String, Tensor>,
    native: &mut HashMap<String, Arc<dyn NativeLinearWeight>>,
) -> Result<()> {
    let w_rel = format!("{rel_base}.weight");
    let w_full = format!("{full_base}.weight");
    if allow_native || vb.contains_tensor(&format!("{rel_base}.comfy_quant")) {
        if let Some(op) = vb.native_linear_weight(&w_rel)? {
            if allow_native || op.supports_embedding_lookup() {
                native.insert(w_full, op);
                return Ok(());
            }
        }
    }
    if candle_gen::candle_layers::stored_ggml::stored_ggml_vb(vb, rel_base)?.is_some() {
        let host_vb = vb.clone().set_device(Device::Cpu);
        out.insert(w_full, host_vb.get_unchecked_dtype(&w_rel, DType::U8)?);
        return Ok(());
    }
    let scales_rel = format!("{rel_base}.scales");
    if vb.contains_tensor(&scales_rel) {
        let host_vb = vb.clone().set_device(Device::Cpu);
        out.insert(w_full, host_vb.get_unchecked_dtype(&w_rel, DType::U32)?);
        out.insert(
            format!("{full_base}.scales"),
            host_vb.get_unchecked_dtype(&scales_rel, DType::F32)?,
        );
        out.insert(
            format!("{full_base}.biases"),
            host_vb.get_unchecked_dtype(&format!("{rel_base}.biases"), DType::F32)?,
        );
        return Ok(());
    }
    out.insert(w_full, vb.get_unchecked(&w_rel)?);
    Ok(())
}

pub(crate) const LANGUAGE_PROJECTIONS: [&str; 7] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];

pub(crate) const LANGUAGE_NORMS: [&str; 4] = [
    "input_layernorm.weight",
    "post_attention_layernorm.weight",
    "self_attn.q_norm.weight",
    "self_attn.k_norm.weight",
];

pub(crate) fn qwen3_vl_config(cfg: &Ideogram4TextEncoderConfig) -> ModelConfig {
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
    }
}

/// The Ideogram 4 Qwen3-VL text-path prompt-embeds encoder, backed by [`candle_llm::CausalLm`].
pub struct Ideogram4TextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
}

impl Ideogram4TextEncoder {
    /// Build under the `language_model.*` prefix. The final `language_model.norm` and `lm_head` are
    /// intentionally not loaded — Ideogram uses the raw (pre-final-norm) intermediate states. Only
    /// the first `max(out_layers) + 1` layers are constructed (higher layers cannot affect the kept
    /// states). `max_seq` is accepted for call-site compatibility (CausalLm builds RoPE tables
    /// per sequence length).
    pub fn new(
        cfg: &Ideogram4TextEncoderConfig,
        out_layers: &[usize],
        _max_seq: usize,
        vb: VarBuilder,
    ) -> Result<Self> {
        Self::load(cfg, out_layers, vb, ComputePrecision::F32)
    }

    pub(crate) fn load(
        cfg: &Ideogram4TextEncoderConfig,
        out_layers: &[usize],
        vb: VarBuilder,
        precision: ComputePrecision,
    ) -> Result<Self> {
        let policy = TapPolicy::blocks(out_layers.to_vec())
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::InterleaveLastDim)
            .with_mask_mode(TapMaskMode::CausalWithPadding);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_layers)
            .map_err(|e| CandleCoreError::Msg(format!("ideogram te: {e}")))?
            .with_weight_prefix("language_model")
            .with_compute_precision(precision)
            .with_prefer_dequant_forward(true);
        let layers_to_load = options.max_layers.unwrap_or(cfg.num_layers);

        let model = if vb.contains_tensor("language_model.embed_tokens.weight") {
            vb.pp("language_model")
        } else if vb.contains_tensor("model.embed_tokens.weight") {
            vb.pp("model")
        } else {
            return Err(CandleCoreError::Msg(
                "Ideogram Qwen text encoder lacks token embeddings".into(),
            ));
        };
        let mut tensors = HashMap::new();
        let mut native = HashMap::new();
        collect_vb_weight(
            &model,
            "embed_tokens",
            "language_model.embed_tokens",
            false,
            &mut tensors,
            &mut native,
        )?;
        for i in 0..layers_to_load {
            let lr = format!("layers.{i}");
            let lf = format!("language_model.layers.{i}");
            for norm in LANGUAGE_NORMS {
                tensors.insert(
                    format!("{lf}.{norm}"),
                    model.get_unchecked(&format!("{lr}.{norm}"))?,
                );
            }
            for proj in LANGUAGE_PROJECTIONS {
                collect_vb_weight(
                    &model,
                    &format!("{lr}.{proj}"),
                    &format!("{lf}.{proj}"),
                    true,
                    &mut tensors,
                    &mut native,
                )?;
            }
        }
        let model_cfg = qwen3_vl_config(cfg);
        let weights = LlmWeights::from_map_with_native(tensors, native, vb.device().clone());
        let lm = CausalLm::from_weights_on_device_with_options(
            &weights,
            "language_model",
            model_cfg,
            None,
            vb.dtype(),
            vb.device(),
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self { lm, policy })
    }

    /// `input_ids` / `attention_mask`: `[B, S]` (ids u32, mask 1=real/0=pad). Returns the
    /// **interleaved** hidden states `[B, S, n·hidden]` — Ideogram's `llm` features. The
    /// final norm is never applied; only layers up to `max(out_layers)` are run.
    pub fn prompt_embeds(&self, input_ids: &Tensor, attention_mask: &Tensor) -> Result<Tensor> {
        let (b, s) = input_ids.dims2()?;
        let mask = build_mask(
            attention_mask,
            b,
            s,
            input_ids.device(),
            self.lm.compute_dtype(),
        )?;
        let output = self
            .lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &self.policy)
            .map_err(from_llm)?
            .into_single()
            .map_err(from_llm)?;
        crate::observe_component_precision("text_encoder", output.device(), output.dtype());
        Ok(output)
    }
}

/// Additive attention mask `[B, 1, S, S]` in the decoder's compute dtype. The attention
/// implementation adds it to the scores directly. Only causal, non-padding keys are visible.
fn build_mask(
    attention_mask: &Tensor,
    b: usize,
    s: usize,
    device: &Device,
    dtype: DType,
) -> Result<Tensor> {
    let am: Vec<i64> = attention_mask
        .to_dtype(DType::I64)?
        .flatten_all()?
        .to_vec1::<i64>()?;
    let mut data = vec![0f32; b * s * s];
    for bi in 0..b {
        for i in 0..s {
            for j in 0..s {
                let allowed = j <= i && am[bi * s + j] == 1;
                if !allowed {
                    data[(bi * s + i) * s + j] = f32::NEG_INFINITY;
                }
            }
        }
    }
    Tensor::from_vec(data, (b, 1, s, s), device)?.to_dtype(dtype)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn padding_mask_matches_bf16_attention_scores() {
        let device = Device::Cpu;
        let padding = Tensor::from_vec(vec![1u32, 0, 1], (1, 3), &device).unwrap();
        let mask = build_mask(&padding, 1, 3, &device, DType::BF16).unwrap();
        assert_eq!(mask.dtype(), DType::BF16);
        let scores = Tensor::zeros((1, 2, 3, 3), DType::BF16, &device).unwrap();
        let visible = scores
            .broadcast_add(&mask)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap()
            .reshape((2, 9))
            .unwrap()
            .to_vec2::<f32>()
            .unwrap();
        let m = f32::NEG_INFINITY;
        assert_eq!(visible, vec![vec![0.0, m, m, 0.0, m, m, 0.0, m, 0.0]; 2]);
    }

    /// A tiny valid Qwen3-VL text-encoder weight map (2 layers, hidden 6, GQA 2/1, head_dim 4) drawn
    /// as **bf16** — modelling the hosted TE, whose weights ship bf16 on disk.
    fn tiny_ideogram_te_map() -> (HashMap<String, Tensor>, Ideogram4TextEncoderConfig) {
        let cfg = Ideogram4TextEncoderConfig {
            hidden_size: 6,
            num_layers: 2,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate_size: 8,
            rms_norm_eps: 1e-6,
            rope_theta: 5_000_000.0,
            vocab_size: 12,
        };
        let (nh, nkv, hd, h, inter, vocab) = (
            cfg.num_heads,
            cfg.num_kv_heads,
            cfg.head_dim,
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.vocab_size,
        );
        let bf16 = |shape: &[usize]| {
            Tensor::randn(0f32, 0.5f32, shape, &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap()
        };
        let mut t = HashMap::new();
        t.insert(
            "language_model.embed_tokens.weight".to_string(),
            bf16(&[vocab, h]),
        );
        for i in 0..cfg.num_layers {
            let p = format!("language_model.layers.{i}");
            t.insert(format!("{p}.input_layernorm.weight"), bf16(&[h]));
            t.insert(format!("{p}.post_attention_layernorm.weight"), bf16(&[h]));
            t.insert(format!("{p}.self_attn.q_proj.weight"), bf16(&[nh * hd, h]));
            t.insert(format!("{p}.self_attn.k_proj.weight"), bf16(&[nkv * hd, h]));
            t.insert(format!("{p}.self_attn.v_proj.weight"), bf16(&[nkv * hd, h]));
            t.insert(format!("{p}.self_attn.o_proj.weight"), bf16(&[h, nh * hd]));
            t.insert(format!("{p}.self_attn.q_norm.weight"), bf16(&[hd]));
            t.insert(format!("{p}.self_attn.k_norm.weight"), bf16(&[hd]));
            t.insert(format!("{p}.mlp.gate_proj.weight"), bf16(&[inter, h]));
            t.insert(format!("{p}.mlp.up_proj.weight"), bf16(&[inter, h]));
            t.insert(format!("{p}.mlp.down_proj.weight"), bf16(&[h, inter]));
        }
        (t, cfg)
    }

    /// The parity gate (sc-12828): a bf16 weight **store** with f32 **compute** is bit-identical to an
    /// f32 store — the disk weights are bf16, so an f32 store only widens them and every matmul still
    /// runs f32 (via `ComputePrecision::F32` on `CausalLm`). CPU-runnable precisely because the
    /// compute never leaves f32.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn bf16_store_prompt_embeds_is_bit_identical_to_f32_store() {
        let (map, cfg) = tiny_ideogram_te_map();
        let out_layers = [0usize, 1];
        let dev = Device::Cpu;
        let ids = Tensor::from_vec(vec![1u32, 5, 3, 9], (1, 4), &dev).unwrap();
        let attn = Tensor::ones((1, 4), DType::U32, &dev).unwrap();

        let vb_f32 = VarBuilder::from_tensors(map.clone(), DType::F32, &dev);
        let out_f32 = Ideogram4TextEncoder::new(&cfg, &out_layers, 64, vb_f32)
            .unwrap()
            .prompt_embeds(&ids, &attn)
            .unwrap();

        let vb_bf16 = VarBuilder::from_tensors(map, DType::BF16, &dev);
        let out_bf16 = Ideogram4TextEncoder::new(&cfg, &out_layers, 64, vb_bf16)
            .unwrap()
            .prompt_embeds(&ids, &attn)
            .unwrap();

        // Interleaved features [B, S, hidden·n] (n = out_layers.len()); f32 either way.
        assert_eq!(out_f32.dtype(), DType::F32);
        assert_eq!(out_bf16.dtype(), DType::F32);
        assert_eq!(out_f32.dims(), &[1, 4, 12]);
        let a = out_f32.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let b = out_bf16.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(
            a.iter().all(|x| x.is_finite()),
            "prompt embeds must be finite"
        );
        assert_eq!(
            a, b,
            "bf16-store prompt_embeds must be bit-identical to the f32-store forward"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::bf16_store_prompt_embeds_is_bit_identical_to_f32_store");
    }
}
