//! Gemma-3-12B-IT language-model forward — the LTX-2.3 text encoder's backbone (S1).
//!
//! Backed by the shared [`mlx_llm::CausalLm`] (`Architecture::Gemma3`, BF16 compute,
//! `ActivationRole::LtxTextEncoder`, `TapPolicy::all_hidden_states()`).
//!
//! - 48 decoder layers, hidden 3840, 16 query / 8 KV heads (GQA), head_dim 256, intermediate 15360.
//! - RMSNorm uses `(1 + weight)`, eps 1e-6; token embeddings scaled by `√hidden_size` in bf16.
//! - Per-layer RoPE base: local 1e4 on sliding layers `(i+1) % 6 != 0`, global 1e6 otherwise.
//! - q/k RMSNorm over head_dim (256), attention scale `query_pre_attn_scalar^-0.5`.
//! - Norm-sandwich block with GeGLU MLP (`ActivationRole::LtxTextEncoder`).
//!
//! [`forward`](GemmaModel::forward) returns the **49 hidden states** the LTX feature extractor
//! consumes: `[embed·√d] + layers[0..46] outputs + norm(layer47 output)`.
//! [`decode_logits`](GemmaModel::decode_logits) drives the prompt enhancer's KV-cached decoding
//! directly through `mlx_llm::CausalLm::decode_logits` and `ContiguousKvCache`.

use mlx_rs::{Array, Dtype};

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::{Architecture, Gemma3Config, LayerAttention, ModelConfig, RopeType};
use mlx_llm::models::CausalLm;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::{AttnMask, ContiguousKvCache, KvCache, QuantSpec};
use mlx_llm::{EncoderLoadOptions, FinalNormPolicy, TapMaskMode, TapPolicy};

/// Additive-mask fill for a blocked `(query, key)` pair.
///
/// Matches `gemma4_te.rs` and `mlx-llm`'s own masks rather than bf16-min: a Gemma-3
/// `sliding_attention` layer sums this mask with its window band, and bf16-min plus a band can
/// overflow to `-inf`. After softmax `exp(-1e30)` is identically 0.
const MASK_NEG: f32 = -1e30;

fn from_llm(err: mlx_llm::Error) -> Error {
    Error::Msg(err.to_string())
}

/// Gemma-3 text-config (the gemma-3-12b-it values).
#[derive(Clone, Copy, Debug)]
pub struct GemmaConfig {
    pub hidden_size: i32,
    pub num_layers: usize,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate: i32,
    pub rms_eps: f32,
    pub query_pre_attn_scalar: f32,
    pub rope_local_base: f32,
    pub rope_global_base: f32,
    pub sliding_window_pattern: usize,
    /// Sliding-window length for the local layers (gemma-3-12b: 1024).
    pub sliding_window: i32,
}

impl GemmaConfig {
    pub fn gemma_3_12b() -> Self {
        Self {
            hidden_size: 3840,
            num_layers: 48,
            num_heads: 16,
            num_kv_heads: 8,
            head_dim: 256,
            intermediate: 15360,
            rms_eps: 1e-6,
            query_pre_attn_scalar: 256.0,
            rope_local_base: 10_000.0,
            rope_global_base: 1_000_000.0,
            sliding_window_pattern: 6,
            sliding_window: 1024,
        }
    }

    fn to_llm_config(self, vocab_size: i32, quant: Option<GemmaQuant>) -> ModelConfig {
        let layer_types =
            Gemma3Config::resolve_layer_types(self.num_layers, self.sliding_window_pattern, None);
        let sliding = LayerAttention {
            head_dim: self.head_dim,
            num_kv_heads: self.num_kv_heads,
            rope_type: RopeType::Default,
            rope_theta: self.rope_local_base,
            partial_rotary_factor: 1.0,
            rope_factor: 1.0,
            sliding_window: Some(self.sliding_window),
            k_eq_v: false,
        };
        let full = LayerAttention {
            head_dim: self.head_dim,
            num_kv_heads: self.num_kv_heads,
            rope_type: RopeType::Default,
            rope_theta: self.rope_global_base,
            partial_rotary_factor: 1.0,
            rope_factor: 1.0,
            sliding_window: None,
            k_eq_v: false,
        };
        let table = Gemma3Config {
            layer_types,
            sliding,
            full,
            sliding_window_pattern: self.sliding_window_pattern,
        }
        .into_layer_table();

        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate,
            num_layers: self.num_layers,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size,
            rms_norm_eps: self.rms_eps,
            rope_theta: self.rope_local_base,
            rope_scaling: None,
            tie_word_embeddings: true,
            architecture: Architecture::Gemma3,
            max_position_embeddings: 0,
            quantization: quant.map(|q| QuantSpec {
                group_size: q.group,
                bits: q.bits,
                grid: Default::default(),
            }),
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: Some(self.query_pre_attn_scalar.round() as i32),
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            uniform_sliding: None,
            gemma4: Some(Box::new(table)),
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LtxTextEncoder,
        }
    }
}

/// Quantization geometry for the Gemma backbone, read from the **Gemma snapshot's** `config.json`
/// `quantization` block (`group_size`, `bits`) — the reference `utils.apply_quantization` source.
/// `None` for the default `gemma-3-12b-it-bf16` (no block → dense bf16 TE).
#[derive(Clone, Copy, Debug)]
pub struct GemmaQuant {
    pub group: i32,
    pub bits: i32,
}

fn is_gemma_backbone_key(rest: &str) -> bool {
    rest.starts_with("embed_tokens.") || rest.starts_with("layers.") || rest.starts_with("norm.")
}

/// The Gemma-3 backbone used as the LTX text encoder and prompt enhancer.
pub struct GemmaModel {
    lm: CausalLm,
    #[allow(dead_code)]
    cfg: GemmaConfig,
}

impl GemmaModel {
    /// Build from a `Weights` map holding the `language_model.model.*` Gemma tensors (bf16) — the
    /// LTX text-encoder snapshot layout. `quant` (the Gemma snapshot's `config.json` `quantization`
    /// block) supplies the stored affine geometry when `.scales` siblings are present; `None` is
    /// the dense bf16 default.
    pub fn from_weights(w: &Weights, cfg: GemmaConfig, quant: Option<GemmaQuant>) -> Result<Self> {
        Self::from_weights_with_prefix(w, cfg, quant, "language_model.model.")
    }

    /// Like [`from_weights`](Self::from_weights) but with an explicit weight-key prefix. The LTX TE
    /// snapshot nests the Gemma under `language_model.model.`; a standalone **mlx_lm** Gemma
    /// checkpoint (e.g. the uncensored 4-bit enhancer) nests it under plain `model.`.
    pub fn from_weights_with_prefix(
        w: &Weights,
        cfg: GemmaConfig,
        quant: Option<GemmaQuant>,
        prefix: &str,
    ) -> Result<Self> {
        let embed_key = format!("{prefix}embed_tokens.weight");
        let vocab_size = w
            .get(&embed_key)
            .ok_or(Error::MissingTensor(embed_key))?
            .shape()[0];

        let scoped = w.select_renamed(|k| {
            let rest = k.strip_prefix(prefix)?;
            if is_gemma_backbone_key(rest) {
                Some(format!("model.{rest}"))
            } else {
                None
            }
        });
        let llm_w = scoped.into_language_weights();
        let model_cfg = cfg.to_llm_config(vocab_size, quant);
        // Load with tied `lm_head` so both `forward` (49-state TE tap) and `decode_logits`
        // (prompt enhancer) run on the same shared `CausalLm`.
        let opts = EncoderLoadOptions::full();
        let lm = CausalLm::from_weights_with_dtypes(
            &llm_w,
            "",
            model_cfg,
            None,
            Dtype::Bfloat16,
            Dtype::Bfloat16,
            &opts,
        )
        .map_err(from_llm)?;

        Ok(Self { lm, cfg })
    }

    /// Additive causal + left-padding mask `(1, 1, L, L)` in bf16. `valid(i,j) = j<=i && mask01[j]`.
    fn causal_padding_mask(&self, mask01: &Array, l: usize) -> Result<Array> {
        let m = mask01.as_slice::<i32>(); // (1, L)
        let mut data = vec![0f32; l * l];
        for i in 0..l {
            for j in 0..l {
                let valid = j <= i && m[j] != 0;
                data[i * l + j] = if valid { 0.0 } else { MASK_NEG };
            }
        }
        Array::from_slice(&data, &[1, 1, l as i32, l as i32])
            .as_dtype(Dtype::Bfloat16)
            .map_err(Error::from)
    }

    /// Run the Gemma forward, returning the **49 hidden states** the LTX feature extractor consumes.
    /// `input_ids` and `mask01` are `(1, L)` (i32); `mask01` is 1 for valid tokens (left-padded).
    pub fn forward(&self, input_ids: &Array, mask01: &Array) -> Result<Vec<Array>> {
        let l = input_ids.shape()[1] as usize;
        let mask = self.causal_padding_mask(mask01, l)?;
        let policy = TapPolicy::all_hidden_states()
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_mask_mode(TapMaskMode::CausalWithPadding);
        self.lm
            .encode_taps(input_ids, AttnMask::Additive(&mask), &policy)
            .map_err(from_llm)?
            .into_list()
            .map_err(from_llm)
    }

    // --- Autoregressive causal-LM path (sc-2845 prompt enhancement) -------------------------------

    /// A fresh, empty [`GemmaKvCache`] sized to this model's layer count.
    pub fn new_cache(&self) -> GemmaKvCache {
        GemmaKvCache(self.lm.new_cache())
    }

    /// Run `input_ids` `(1, L)` at absolute start position `offset`, appending K/V to `cache`, and
    /// return the **last position's** logits `(1, vocab)` (bf16). Call once with the full prompt
    /// (`offset = 0`) to prefill, then once per generated token (`L = 1`, `offset` = current
    /// length).
    pub fn decode_logits(
        &self,
        input_ids: &Array,
        cache: &mut GemmaKvCache,
        offset: i32,
    ) -> Result<Array> {
        self.lm
            .decode_logits(input_ids, &mut cache.0, offset)
            .map_err(from_llm)
    }
}

/// Additive-mask values (row-major `(q_len, k_len)`): `0.0` where the query may attend, `neg` where
/// it is blocked. Query row `r` is at absolute position `q_offset + r`; key column `j` at position
/// `j`. Blocked unless causal (`j ≤ pos`) and — when `window` is set — within the sliding window
/// (`pos − j < window`). Pure (no MLX), so the masking logic is unit-testable.
#[cfg(test)]
fn causal_window_mask_values(
    q_len: i32,
    k_len: i32,
    q_offset: i32,
    window: Option<i32>,
    neg: f32,
) -> Vec<f32> {
    let mut data = vec![0f32; (q_len * k_len) as usize];
    for r in 0..q_len {
        let pos = q_offset + r;
        for j in 0..k_len {
            let causal = j <= pos;
            let in_window = window.is_none_or(|w| pos - j < w);
            if !(causal && in_window) {
                data[(r * k_len + j) as usize] = neg;
            }
        }
    }
    data
}

#[cfg(test)]
mod decode_mask_tests {
    use super::causal_window_mask_values;
    const NEG: f32 = -1.0; // a sentinel "blocked" value for readable assertions

    #[test]
    fn single_query_full_causal_row_is_all_zeros() {
        assert!(causal_window_mask_values(1, 6, 5, None, NEG)
            .iter()
            .all(|&x| x == 0.0));
    }

    #[test]
    fn single_query_within_window_is_all_zeros() {
        assert!(causal_window_mask_values(1, 6, 5, Some(8), NEG)
            .iter()
            .all(|&x| x == 0.0));
    }

    #[test]
    fn single_query_beyond_window_blocks_oldest_keys() {
        assert_eq!(
            causal_window_mask_values(1, 6, 5, Some(3), NEG),
            vec![NEG, NEG, NEG, 0.0, 0.0, 0.0]
        );
    }

    #[test]
    fn prefill_is_lower_triangular() {
        assert_eq!(
            causal_window_mask_values(3, 3, 0, None, NEG),
            vec![0.0, NEG, NEG, 0.0, 0.0, NEG, 0.0, 0.0, 0.0]
        );
    }
}

/// Per-layer rolling K/V cache for autoregressive decoding ([`GemmaModel::decode_logits`]),
/// backed by [`mlx_llm::primitives::ContiguousKvCache`].
pub struct GemmaKvCache(ContiguousKvCache);

impl GemmaKvCache {
    /// Positions the cache holds — the next decode step's start position (`0` when empty).
    pub fn offset(&self) -> i32 {
        self.0.offset()
    }
}

#[cfg(test)]
mod tests {
    use mlx_llm::primitives::{Projection, QuantSpec};
    use mlx_rs::ops::{abs, dequantize, max as max_op, quantize, subtract};
    use mlx_rs::{Array, Dtype};

    /// The TE-quant consumption mechanics (sc-2686): a quantized [`Projection`] forward reproduces
    /// the explicitly-dequantized dense forward (the same packed weights both sides, fp32
    /// accumulation).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn quant_linear_matches_dequantized_dense() {
        let wv: Vec<f32> = (0..64 * 128).map(|i| (i as f32 * 0.01).sin()).collect();
        let w = Array::from_slice(&wv, &[64, 128])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let (q, scales, biases) = quantize(&w, 64, 8).unwrap();

        let dense = Projection::load(
            dequantize(&q, &scales, Some(&biases), Some(64), Some(8))
                .unwrap()
                .as_dtype(Dtype::Float32)
                .unwrap(),
            None,
        )
        .unwrap();
        let quant =
            Projection::from_quantized(q, scales, biases, QuantSpec::q8(), Dtype::Float32).unwrap();

        let xv: Vec<f32> = (0..3 * 128).map(|i| (i as f32 * 0.017).cos()).collect();
        let x = Array::from_slice(&xv, &[3, 128]);
        let yd = dense.forward(&x).unwrap();
        let yq = quant.forward(&x).unwrap();
        assert_eq!(yq.shape(), &[3, 64], "x[3,128] · wᵀ[128,64]");
        let delta = abs(subtract(&yd, &yq).unwrap()).unwrap();
        let mag = abs(&yd).unwrap();
        let diff = max_op(&delta, None).unwrap().item::<f32>();
        let denom = max_op(&mag, None).unwrap().item::<f32>().max(1e-6);
        assert!(
            diff / denom < 1e-2,
            "quant forward rel {:.3e}",
            diff / denom
        );
        crate::model_inference_device::record_model_inference_device();
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED gemma::tests::quant_linear_matches_dequantized_dense"
        );
    }
}

/// sc-18763: pin exactly which Gemma hidden states [`GemmaModel::forward`] returns — the count and
/// which slot carries the final norm. The LTX caption feature extractor concatenates ALL returned
/// states (`flat_dim = hidden_size * (num_layers+1)`, `text_encoder.rs`'s `normed_hidden`); an
/// off-by-one here (dropping/duplicating a layer, or skipping/misplacing the final norm) changes
/// every downstream number by a small amount that a smoke render would not catch, exactly the
/// hazard the story called out. Synthetic tiny weights only — no real Gemma checkpoint needed.
#[cfg(test)]
pub(crate) mod hidden_state_pinning_tests {
    use super::*;
    use mlx_gen::testing::max_abs_diff_host;
    use std::collections::HashMap;

    pub(crate) fn tiny_cfg(num_layers: usize) -> GemmaConfig {
        GemmaConfig {
            hidden_size: 8,
            num_layers,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate: 8,
            rms_eps: 1e-6,
            query_pre_attn_scalar: 4.0,
            rope_local_base: 10_000.0,
            rope_global_base: 1_000_000.0,
            sliding_window_pattern: 6,
            sliding_window: 1024,
        }
    }

    /// Deterministic, non-degenerate (non-zero, non-uniform) fill so RMSNorm/attention behave
    /// generically rather than hitting a zero-weight special case.
    fn fill(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.037).sin() * 0.1)
            .collect()
    }

    fn put(m: &mut HashMap<String, Array>, key: &str, shape: &[i32], seed: f32) {
        let n: usize = shape.iter().map(|&d| d as usize).product();
        m.insert(
            key.to_string(),
            Array::from_slice(&fill(n, seed), shape)
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
    }

    /// A tiny, fully-synthetic Gemma weight set (unprefixed keys — `from_weights_with_prefix(..,
    /// "")`) covering every tensor `from_weights_with_prefix` requires.
    pub(crate) fn tiny_weights(cfg: &GemmaConfig, vocab: i32, seed: f32) -> Weights {
        let mut m: HashMap<String, Array> = HashMap::new();
        put(
            &mut m,
            "embed_tokens.weight",
            &[vocab, cfg.hidden_size],
            seed,
        );
        for i in 0..cfg.num_layers {
            let b = format!("layers.{i}.");
            let s = seed + i as f32;
            put(
                &mut m,
                &format!("{b}input_layernorm.weight"),
                &[cfg.hidden_size],
                s + 1.0,
            );
            put(
                &mut m,
                &format!("{b}post_attention_layernorm.weight"),
                &[cfg.hidden_size],
                s + 2.0,
            );
            put(
                &mut m,
                &format!("{b}pre_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
                s + 3.0,
            );
            put(
                &mut m,
                &format!("{b}post_feedforward_layernorm.weight"),
                &[cfg.hidden_size],
                s + 4.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.q_proj.weight"),
                &[cfg.num_heads * cfg.head_dim, cfg.hidden_size],
                s + 5.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.k_proj.weight"),
                &[cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size],
                s + 6.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.v_proj.weight"),
                &[cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size],
                s + 7.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.o_proj.weight"),
                &[cfg.hidden_size, cfg.num_heads * cfg.head_dim],
                s + 8.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.q_norm.weight"),
                &[cfg.head_dim],
                s + 9.0,
            );
            put(
                &mut m,
                &format!("{b}self_attn.k_norm.weight"),
                &[cfg.head_dim],
                s + 10.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.gate_proj.weight"),
                &[cfg.intermediate, cfg.hidden_size],
                s + 11.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.up_proj.weight"),
                &[cfg.intermediate, cfg.hidden_size],
                s + 12.0,
            );
            put(
                &mut m,
                &format!("{b}mlp.down_proj.weight"),
                &[cfg.hidden_size, cfg.intermediate],
                s + 13.0,
            );
        }
        put(&mut m, "norm.weight", &[cfg.hidden_size], seed + 100.0);
        Weights::from_map(m)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn forward_returns_exactly_num_layers_plus_one_hidden_states() {
        for num_layers in [1usize, 2, 3, 5] {
            let cfg = tiny_cfg(num_layers);
            let w = tiny_weights(&cfg, 6, 0.0);
            let model = GemmaModel::from_weights_with_prefix(&w, cfg, None, "").unwrap();
            let ids = Array::from_slice(&[0i32, 1, 2], &[1, 3]);
            let mask = Array::from_slice(&[1i32, 1, 1], &[1, 3]);
            let hiddens = model.forward(&ids, &mask).unwrap();
            assert_eq!(
                hiddens.len(),
                num_layers + 1,
                "num_layers={num_layers}: the LTX feature extractor concatenates ALL returned \
                 hidden states (flat_dim = hidden_size · (num_layers+1)); an off-by-one here \
                 silently drops or duplicates a layer's contribution with no visible failure in a \
                 smoke render"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::forward_returns_exactly_num_layers_plus_one_hidden_states");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn hidden_state_zero_is_exactly_the_scaled_embedding_lookup() {
        let cfg = tiny_cfg(2);
        let w = tiny_weights(&cfg, 6, 0.0);
        let model = GemmaModel::from_weights_with_prefix(&w, cfg, None, "").unwrap();
        let ids = Array::from_slice(&[3i32, 1], &[1, 2]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);
        let hiddens = model.forward(&ids, &mask).unwrap();

        let embed = w
            .require("embed_tokens.weight")
            .unwrap()
            .as_dtype(Dtype::Float32)
            .unwrap();
        let embed_slice = embed.as_slice::<f32>();
        let hidden = cfg.hidden_size as usize;
        let scale = (cfg.hidden_size as f32).sqrt();
        let row = |id: usize| -> Vec<f32> {
            embed_slice[id * hidden..(id + 1) * hidden]
                .iter()
                .map(|v| v * scale)
                .collect()
        };
        let want: Vec<f32> = [row(3), row(1)].concat();
        let want = Array::from_slice(&want, &[1, 2, cfg.hidden_size]);
        assert!(
            max_abs_diff_host(&hiddens[0], &want) < 5e-3,
            "hidden_states[0] must be exactly the scaled embedding lookup (index 0 pinning)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::hidden_state_zero_is_exactly_the_scaled_embedding_lookup");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn only_the_last_hidden_state_carries_the_final_norm() {
        let cfg = tiny_cfg(2);
        let ids = Array::from_slice(&[0i32, 1], &[1, 2]);
        let mask = Array::from_slice(&[1i32, 1], &[1, 2]);

        let w_a = tiny_weights(&cfg, 6, 0.0);
        let model_a = GemmaModel::from_weights_with_prefix(&w_a, cfg, None, "").unwrap();
        let hiddens_a = model_a.forward(&ids, &mask).unwrap();

        let mut w_b_map: HashMap<String, Array> = HashMap::new();
        for k in w_a.keys() {
            w_b_map.insert(k.to_string(), w_a.get(k).unwrap().clone());
        }
        w_b_map.insert(
            "norm.weight".to_string(),
            Array::from_slice(&vec![9.0f32; cfg.hidden_size as usize], &[cfg.hidden_size])
                .as_dtype(Dtype::Bfloat16)
                .unwrap(),
        );
        let w_b = Weights::from_map(w_b_map);
        let model_b = GemmaModel::from_weights_with_prefix(&w_b, cfg, None, "").unwrap();
        let hiddens_b = model_b.forward(&ids, &mask).unwrap();

        assert_eq!(hiddens_a.len(), hiddens_b.len());
        let last = hiddens_a.len() - 1;
        for i in 0..last {
            assert!(
                max_abs_diff_host(&hiddens_a[i], &hiddens_b[i]) < 1e-6,
                "perturbing the FINAL norm changed hidden_states[{i}], which is not the final index"
            );
        }
        assert!(
            max_abs_diff_host(&hiddens_a[last], &hiddens_b[last]) > 1e-3,
            "perturbing the FINAL norm must change the LAST hidden state (the final-norm slot)"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::only_the_last_hidden_state_carries_the_final_norm");
    }
}
