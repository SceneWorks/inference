//! **UMT5-XXL** text encoder facade backed by the shared L2
//! [`candle_gen::towers::t5::T5Encoder`] (`RelPosBiasMode::PerLayer`, `SW-7004`).

use candle_gen::candle_core::{Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::quant::MLX_GROUP_SIZE;
use candle_gen::towers::t5::{T5Config, T5Encoder};

use crate::config::TextEncoderConfig;

/// Wan UMT5-XXL encoder backed by [`candle_gen::towers::t5::T5Encoder`].
pub struct Umt5Encoder {
    inner: T5Encoder,
}

impl Umt5Encoder {
    /// Distinct retained projection weights and the dense device embedding, when present.
    pub fn resident_weight_bytes(&self) -> usize {
        self.inner.resident_weight_bytes()
    }

    pub fn new(cfg: &TextEncoderConfig, vb: VarBuilder) -> Result<Self> {
        let t5_cfg = T5Config {
            vocab_size: cfg.vocab_size,
            d_model: cfg.d_model,
            d_kv: cfg.d_kv,
            d_ff: cfg.d_ff,
            num_layers: cfg.num_layers,
            num_heads: cfg.num_heads,
            relative_attention_num_buckets: cfg.num_buckets,
            relative_attention_max_distance: cfg.max_distance,
            layer_norm_epsilon: cfg.eps,
        };
        Ok(Self {
            inner: T5Encoder::new_umt5(&t5_cfg, vb, MLX_GROUP_SIZE)?,
        })
    }

    /// `input_ids`: `[1, S]` (u32) → prompt embeds `[1, S, d_model]` at the encoder's load dtype.
    pub fn encode(&self, input_ids: &Tensor) -> Result<Tensor> {
        self.inner.forward_in_load_dtype(input_ids, None)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};
    use candle_gen::candle_nn::{VarBuilder, VarMap};

    fn tiny_cfg() -> TextEncoderConfig {
        TextEncoderConfig {
            vocab_size: 16,
            d_model: 8,
            d_ff: 16,
            d_kv: 4,
            num_heads: 2,
            num_layers: 1,
            num_buckets: 8,
            max_distance: 128,
            eps: 1e-6,
            max_length: 512,
            pad_token_id: 0,
        }
    }

    fn build_at(dtype: DType) -> Umt5Encoder {
        let cfg = tiny_cfg();
        let varmap = VarMap::new();
        let vb = VarBuilder::from_varmap(&varmap, dtype, &Device::Cpu);
        Umt5Encoder::new(&cfg, vb).expect("tiny encoder")
    }

    #[test]
    fn encoder_weights_load_at_bf16() {
        let te = build_at(DType::BF16);
        assert_eq!(
            te.inner.final_layer_norm_dtype(),
            DType::BF16,
            "the bf16-loaded encoder must hold bf16 weights (the footprint win)"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn f32_encode_runs_and_is_finite() {
        let te = build_at(DType::F32);
        let ids = Tensor::from_vec(vec![1u32, 2, 3], (1, 3), &Device::Cpu).unwrap();
        let out = te.encode(&ids).expect("f32 encode");
        assert_eq!(out.dtype(), DType::F32);
        assert_eq!(out.dims3().unwrap(), (1, 3, 8));
        let flat: Vec<f32> = out.flatten_all().unwrap().to_vec1().unwrap();
        assert!(
            flat.iter().all(|v| v.is_finite()),
            "f32 encode must be finite"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED text_encoder::tests::f32_encode_runs_and_is_finite"
        );
    }
}
