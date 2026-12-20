//! Z-Image Qwen3 text encoder backed by [`candle_llm::CausalLm`] + [`candle_llm::TapPolicy::penultimate`].
//!
//! Returns the raw second-to-last decoder layer with no final normalization, using early-exit
//! loading (`n_layers - 1` blocks loaded and executed, skipping the unused final layer, norm, and
//! `lm_head`). Dense sources use Candle's normal projection layout. Packed sources retain packed
//! weights (stored GGML or MLX-affine triples) and dequantize only selected embedding rows.

use std::collections::HashMap;
use std::sync::Arc;

use candle_gen::candle_core::{DType, Device, Result, Tensor};
use candle_gen::candle_nn::linear::NativeLinearWeight;
use candle_gen::candle_nn::VarBuilder;
#[cfg(any(test, all(test, feature = "cuda")))]
use candle_gen::quant::QLinear;
#[cfg(test)]
use candle_gen::quant::{self, QEmbedding};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights;
use candle_llm::{
    Architecture, CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine,
    TapMaskMode, TapPolicy,
};

pub(crate) use candle_transformers::models::z_image::text_encoder::TextEncoderConfig;

#[derive(Clone, Copy)]
enum WeightStorage {
    Dense,
    DetectPacked,
}

#[cfg(all(test, feature = "cuda"))]
pub(crate) fn combined_fp8_qwen3_q_projection(vb: &VarBuilder) -> Result<QLinear> {
    let cfg = TextEncoderConfig::z_image();
    WeightStorage::Dense.linear(
        vb,
        "q_proj",
        cfg.hidden_size,
        cfg.num_attention_heads * cfg.head_dim,
        cfg.attention_bias,
    )
}

#[cfg(test)]
impl WeightStorage {
    fn linear(
        self,
        vb: &VarBuilder,
        name: &str,
        input: usize,
        output: usize,
        bias: bool,
    ) -> Result<QLinear> {
        match self {
            Self::Dense if bias => QLinear::linear(input, output, vb.pp(name)),
            Self::Dense => QLinear::linear_no_bias(input, output, vb.pp(name)),
            Self::DetectPacked => QLinear::linear_detect(input, output, vb, name, bias),
        }
    }

    fn embedding(
        self,
        vb: &VarBuilder,
        name: &str,
        vocab: usize,
        hidden: usize,
    ) -> Result<QEmbedding> {
        match self {
            Self::Dense => QEmbedding::embedding(vocab, hidden, vb.pp(name)),
            Self::DetectPacked => quant::embedding(vb, name, vocab, hidden),
        }
    }
}

fn llm_err(e: candle_llm::Error) -> candle_gen::candle_core::Error {
    candle_gen::candle_core::Error::Msg(format!("z-image text encoder: {e}"))
}

fn z_image_tap_policy(num_layers: usize) -> TapPolicy {
    let base = if num_layers >= 2 {
        TapPolicy::penultimate()
    } else {
        TapPolicy::hidden_states(vec![0])
    };
    base.with_final_norm(FinalNormPolicy::None)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::Causal)
}

fn z_image_model_config(cfg: &TextEncoderConfig) -> ModelConfig {
    ModelConfig {
        hidden_size: cfg.hidden_size as i32,
        intermediate_size: cfg.intermediate_size as i32,
        num_layers: cfg.num_hidden_layers,
        num_heads: cfg.num_attention_heads as i32,
        num_kv_heads: cfg.num_key_value_heads as i32,
        head_dim: cfg.head_dim as i32,
        vocab_size: cfg.vocab_size as i32,
        rms_norm_eps: cfg.rms_norm_eps as f32,
        rope_theta: cfg.rope_theta as f32,
        rope_scaling: None,
        tie_word_embeddings: true,
        architecture: Architecture::Qwen3,
        max_position_embeddings: cfg.max_position_embeddings as i32,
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

/// Insert a projection (or token embedding) from `vb` into `tensors`/`native` under `full_base`,
/// preserving checkpoint-native projections (e.g. FP8/ConvRot) and respecting `WeightStorage` so
/// dense loads ignore affine siblings and packed loads preserve stored GGML / MLX-affine triples
/// without casting packed codes to floats.
#[allow(clippy::too_many_arguments)]
fn collect_linear_or_embed(
    vb: &VarBuilder,
    rel_base: &str,
    full_base: &str,
    rows: usize,
    cols: usize,
    bias: bool,
    allow_native: bool,
    storage: WeightStorage,
    tensors: &mut HashMap<String, Tensor>,
    native: &mut HashMap<String, Arc<dyn NativeLinearWeight>>,
) -> Result<()> {
    let w_rel = format!("{rel_base}.weight");
    let w_full = format!("{full_base}.weight");
    if allow_native {
        if let Some(op) = vb.native_linear_weight_with_shape(&w_rel, Some((rows, cols)))? {
            native.insert(w_full, op);
            if bias {
                let b_key = format!("{rel_base}.bias");
                if vb.contains_tensor(&b_key) {
                    tensors.insert(format!("{full_base}.bias"), vb.get(rows, &b_key)?);
                }
            }
            return Ok(());
        }
    }
    if matches!(storage, WeightStorage::DetectPacked) {
        if candle_gen::candle_layers::stored_ggml::stored_ggml_vb(vb, rel_base)?.is_some() {
            let w_vb = vb.clone().set_dtype(DType::U8).set_device(Device::Cpu);
            tensors.insert(w_full, w_vb.get_unchecked(&w_rel)?);
            if bias {
                let b_key = format!("{rel_base}.bias");
                if vb.contains_tensor(&b_key) {
                    tensors.insert(format!("{full_base}.bias"), vb.get(rows, &b_key)?);
                }
            }
            return Ok(());
        }
        let scales_key = format!("{rel_base}.scales");
        if vb.contains_tensor(&scales_key) {
            let w_vb = vb.clone().set_dtype(DType::U32).set_device(Device::Cpu);
            let s_vb = vb.clone().set_dtype(DType::F32).set_device(Device::Cpu);
            tensors.insert(w_full, w_vb.get_unchecked(&w_rel)?);
            tensors.insert(
                format!("{full_base}.scales"),
                s_vb.get_unchecked(&scales_key)?,
            );
            tensors.insert(
                format!("{full_base}.biases"),
                s_vb.get_unchecked(&format!("{rel_base}.biases"))?,
            );
            if bias {
                let b_key = format!("{rel_base}.bias");
                if vb.contains_tensor(&b_key) {
                    tensors.insert(format!("{full_base}.bias"), vb.get(rows, &b_key)?);
                }
            }
            return Ok(());
        }
    }

    tensors.insert(w_full, vb.get((rows, cols), &w_rel)?);
    if bias {
        let b_key = format!("{rel_base}.bias");
        if vb.contains_tensor(&b_key) {
            tensors.insert(format!("{full_base}.bias"), vb.get(rows, &b_key)?);
        }
    }
    Ok(())
}

fn collect_weights(
    cfg: &TextEncoderConfig,
    vb: &VarBuilder,
    loaded_layers: usize,
    storage: WeightStorage,
) -> Result<Weights> {
    let vb_model = vb.pp("model");
    let mut tensors = HashMap::new();
    let mut native = HashMap::new();

    collect_linear_or_embed(
        &vb_model,
        "embed_tokens",
        "model.embed_tokens",
        cfg.vocab_size,
        cfg.hidden_size,
        false,
        false,
        storage,
        &mut tensors,
        &mut native,
    )?;

    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let attn_bias = cfg.attention_bias;

    for i in 0..loaded_layers {
        let lp = format!("layers.{i}");
        let full = format!("model.{lp}");
        let vb_l = vb_model.pp(&lp);

        tensors.insert(
            format!("{full}.input_layernorm.weight"),
            vb_l.get(cfg.hidden_size, "input_layernorm.weight")?,
        );
        tensors.insert(
            format!("{full}.post_attention_layernorm.weight"),
            vb_l.get(cfg.hidden_size, "post_attention_layernorm.weight")?,
        );
        tensors.insert(
            format!("{full}.self_attn.q_norm.weight"),
            vb_l.get(cfg.head_dim, "self_attn.q_norm.weight")?,
        );
        tensors.insert(
            format!("{full}.self_attn.k_norm.weight"),
            vb_l.get(cfg.head_dim, "self_attn.k_norm.weight")?,
        );

        collect_linear_or_embed(
            &vb_l,
            "self_attn.q_proj",
            &format!("{full}.self_attn.q_proj"),
            q_dim,
            cfg.hidden_size,
            attn_bias,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "self_attn.k_proj",
            &format!("{full}.self_attn.k_proj"),
            kv_dim,
            cfg.hidden_size,
            attn_bias,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "self_attn.v_proj",
            &format!("{full}.self_attn.v_proj"),
            kv_dim,
            cfg.hidden_size,
            attn_bias,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "self_attn.o_proj",
            &format!("{full}.self_attn.o_proj"),
            cfg.hidden_size,
            q_dim,
            attn_bias,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "mlp.gate_proj",
            &format!("{full}.mlp.gate_proj"),
            cfg.intermediate_size,
            cfg.hidden_size,
            false,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "mlp.up_proj",
            &format!("{full}.mlp.up_proj"),
            cfg.intermediate_size,
            cfg.hidden_size,
            false,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
        collect_linear_or_embed(
            &vb_l,
            "mlp.down_proj",
            &format!("{full}.mlp.down_proj"),
            cfg.hidden_size,
            cfg.intermediate_size,
            false,
            true,
            storage,
            &mut tensors,
            &mut native,
        )?;
    }

    Ok(Weights::from_map_with_native(
        tensors,
        native,
        vb.device().clone(),
    ))
}

/// Qwen3 conditioning from the checkpoint's `model.*` keys, backed by [`candle_llm::CausalLm`].
pub(crate) struct ZImageTextEncoder {
    lm: CausalLm,
    policy: TapPolicy,
}

impl ZImageTextEncoder {
    /// Load a dense snapshot, normalized import, or training checkpoint.
    pub(crate) fn new(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        Self::load(cfg, vb, WeightStorage::Dense)
    }

    /// Load a packed snapshot, retaining dense tensors at keys without affine triples.
    pub(crate) fn new_packed(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        Self::load(cfg, vb, WeightStorage::DetectPacked)
    }

    fn load(cfg: &TextEncoderConfig, vb: VarBuilder, storage: WeightStorage) -> Result<Self> {
        let policy = z_image_tap_policy(cfg.num_hidden_layers);
        let model_cfg = z_image_model_config(cfg);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.num_hidden_layers)
            .map_err(|e| candle_gen::candle_core::Error::Msg(format!("z-image load options: {e}")))?
            .with_weight_prefix("model")
            .with_prefer_dequant_forward(true);
        let loaded_layers = options
            .resolve_num_layers(cfg.num_hidden_layers)
            .map_err(|e| {
                candle_gen::candle_core::Error::Msg(format!("z-image load layers: {e}"))
            })?;
        let weights = collect_weights(cfg, &vb, loaded_layers, storage)?;
        let lm = CausalLm::from_weights_on_device_with_options(
            &weights,
            "model",
            model_cfg,
            None,
            vb.dtype(),
            vb.device(),
            &options,
        )
        .map_err(llm_err)?;
        Ok(Self { lm, policy })
    }

    /// Encode `input_ids` `(B, seq_len)` → the layer[-2] hidden states `(B, seq_len, hidden)`, WITHOUT
    /// the final RMSNorm (the Z-Image convention the pipeline's `cap_feats` relies on).
    pub(crate) fn forward(&self, input_ids: &Tensor) -> Result<Tensor> {
        let taps = self
            .lm
            .encode_taps(input_ids, AttnMask::Causal, &self.policy)
            .map_err(llm_err)?;
        taps.into_single().map_err(llm_err)
    }
}

#[cfg(test)]
mod parity_tests {
    //! Check both dense loading paths against the stock encoder with shared `VarMap` weights.
    use super::*;
    use candle_gen::candle_core::{Device, Tensor};
    use candle_gen::candle_nn::{VarBuilder, VarMap};
    use candle_transformers::models::z_image::text_encoder::ZImageTextEncoder as StockTe;

    #[test]
    fn dense_loading_ignores_affine_siblings() -> Result<()> {
        let dev = Device::Cpu;
        let weights = [
            (
                "tokens.weight".into(),
                Tensor::zeros((4, 64), DType::F32, &dev)?,
            ),
            (
                "tokens.scales".into(),
                Tensor::ones((4, 1), DType::F32, &dev)?,
            ),
            (
                "proj.weight".into(),
                Tensor::zeros((4, 64), DType::F32, &dev)?,
            ),
            (
                "proj.scales".into(),
                Tensor::ones((4, 1), DType::F32, &dev)?,
            ),
        ]
        .into_iter()
        .collect();
        let vb = VarBuilder::from_tensors(weights, DType::F32, &dev);
        assert!(WeightStorage::Dense
            .embedding(&vb, "tokens", 4, 64)?
            .resident_storage()
            .is_none());
        assert!(!WeightStorage::Dense
            .linear(&vb, "proj", 64, 4, false)?
            .is_quantized());
        assert!(WeightStorage::DetectPacked
            .embedding(&vb, "tokens", 4, 64)
            .is_err());
        assert!(WeightStorage::DetectPacked
            .linear(&vb, "proj", 64, 4, false)
            .is_err());
        Ok(())
    }

    /// A tiny Qwen3 config: hidden 32, 4 heads / 2 kv-heads, head_dim 8, 4 layers — enough to exercise
    /// GQA repeat + per-head norm + the layer[-2] return cheaply on CPU.
    fn tiny_cfg() -> TextEncoderConfig {
        let mut cfg = TextEncoderConfig::z_image();
        cfg.vocab_size = 64;
        cfg.hidden_size = 32;
        cfg.intermediate_size = 48;
        cfg.num_hidden_layers = 4;
        cfg.num_attention_heads = 4;
        cfg.num_key_value_heads = 2;
        cfg.head_dim = 8;
        cfg
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn vendored_dense_te_matches_stock_forward() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let vm = VarMap::new();
        let vb = VarBuilder::from_varmap(&vm, DType::F32, &dev);
        // The dense constructor populates the VarMap. Both the packed loader's dense fallback
        // and the stock encoder read those same weights.
        let dense = ZImageTextEncoder::new(&cfg, vb.clone()).unwrap();
        let packed_fallback = ZImageTextEncoder::new_packed(&cfg, vb.clone()).unwrap();
        let stock = StockTe::new(&cfg, vb).unwrap();

        let ids = Tensor::from_vec(vec![1u32, 5, 12, 0, 3, 7], (1, 6), &dev).unwrap();
        let y_s = __model_proof_output!(stock.forward(&ids)).unwrap();
        for encoder in [dense, packed_fallback] {
            let y_v = __model_proof_output!(encoder.forward(&ids)).unwrap();
            assert_eq!(y_v.dims(), y_s.dims());
            let diff = (y_v - &y_s)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(diff < 1e-5, "dense TE diverged from stock by {diff}");
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::parity_tests::vendored_dense_te_matches_stock_forward");
    }
}
