//! Gemma-3-12B text encoder — the LTX-2.3 text-encoder backbone.
//!
//! Backed by the shared [`candle_llm::models::CausalLm`] (`Architecture::Gemma3`, BF16 compute,
//! `TapPolicy::all_hidden_states()`). Returns the **49 hidden states** (scaled embedding + each
//! of 48 layer outputs, the last final-normed) that the LTX feature extractor concatenates and
//! projects.
//!
//! Gemma specifics handled by `candle-llm`: RMSNorm scales by `(1 + weight)` (eps 1e-6); token
//! embeddings `×√hidden_size` (bf16); per-layer RoPE base (local 1e4 on sliding layers
//! `(i+1)%6 != 0`, global 1e6 otherwise); q/k RMSNorm over head_dim (256); GQA (16 q / 8 kv
//! heads); attention scale `256^-0.5`; GeGLU MLP; norm-sandwich block.

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Device, Error as CandleError, Result, Tensor};
use candle_gen::candle_nn::VarBuilder;
#[cfg(test)]
use candle_gen::rope::{RopeLayout, RopeSpec};

use candle_llm::config::{Architecture, Gemma3Config, LayerAttention, ModelConfig, RopeType};
use candle_llm::models::CausalLm;
use candle_llm::primitives::{AttnMask, Weights as LlmWeights};
use candle_llm::{EncoderLoadOptions, FinalNormPolicy, TapMaskMode, TapPolicy};

use crate::config::GemmaConfig;

/// Additive-mask fill for a blocked `(query, key)` pair.
///
/// Matches `gemma4_te.rs` and `candle-llm`'s own masks rather than bf16-min: a Gemma-3
/// `sliding_attention` layer sums this mask with its window band, and bf16-min plus a band can
/// overflow to `-inf`. After softmax `exp(-1e30)` is identically 0.
const MASK_NEG: f32 = -1e30;

/// Gemma-3-12B sliding-window length for local attention layers.
const GEMMA3_SLIDING_WINDOW: i32 = 1024;

#[cfg(test)]
const GEMMA_ROPE: RopeSpec = RopeSpec::split_half(RopeLayout::Bhsd);

fn from_llm(err: candle_llm::Error) -> CandleError {
    CandleError::Msg(err.to_string())
}

fn to_llm_config(cfg: &GemmaConfig) -> ModelConfig {
    let layer_types =
        Gemma3Config::resolve_layer_types(cfg.num_layers, cfg.sliding_window_pattern, None);
    let sliding = LayerAttention {
        head_dim: cfg.head_dim as i32,
        num_kv_heads: cfg.num_kv_heads as i32,
        rope_type: RopeType::Default,
        rope_theta: cfg.rope_theta_local as f32,
        partial_rotary_factor: 1.0,
        rope_factor: 1.0,
        sliding_window: Some(GEMMA3_SLIDING_WINDOW),
        k_eq_v: false,
    };
    let full = LayerAttention {
        head_dim: cfg.head_dim as i32,
        num_kv_heads: cfg.num_kv_heads as i32,
        rope_type: RopeType::Default,
        rope_theta: cfg.rope_theta_global as f32,
        partial_rotary_factor: 1.0,
        rope_factor: 1.0,
        sliding_window: None,
        k_eq_v: false,
    };
    let table = Gemma3Config {
        layer_types,
        sliding,
        full,
        sliding_window_pattern: cfg.sliding_window_pattern,
    }
    .into_layer_table();

    ModelConfig {
        hidden_size: cfg.hidden_size as i32,
        intermediate_size: cfg.intermediate_size as i32,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads as i32,
        num_kv_heads: cfg.num_kv_heads as i32,
        head_dim: cfg.head_dim as i32,
        vocab_size: cfg.vocab_size as i32,
        rms_norm_eps: cfg.rms_eps as f32,
        rope_theta: cfg.rope_theta_local as f32,
        rope_scaling: None,
        tie_word_embeddings: true,
        architecture: Architecture::Gemma3,
        max_position_embeddings: 0,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: Some(cfg.query_pre_attn_scalar.round() as i32),
        partial_rotary_factor: 1.0,
        mla: None,
        yarn: None,
        mrope_section: None,
        uniform_sliding: None,
        gemma4: Some(Box::new(table)),
        stored_overrides: Default::default(),
    }
}

/// Insert one projection or embedding (`{base}.weight`, checkpoint-native projection, MLX packed
/// `.scales`/`.biases`, or stored GGML U8 blocks) from `vb` into `map`/`native`, host-staging
/// packed codecs for `candle-llm`.
fn insert_proj(
    map: &mut HashMap<String, Tensor>,
    native: &mut HashMap<
        String,
        std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>,
    >,
    vb: &VarBuilder,
    base: &str,
    allow_native: bool,
    dtype: DType,
) -> Result<()> {
    let wkey = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    if allow_native {
        if let Some(op) = vb.native_linear_weight(&wkey)? {
            native.insert(wkey, op);
            return Ok(());
        }
    }
    if vb.contains_tensor(&scales_key) {
        let host_vb = vb.clone().set_device(Device::Cpu);
        map.insert(
            wkey.clone(),
            host_vb.get_unchecked_dtype(&wkey, DType::U32)?,
        );
        map.insert(
            scales_key.clone(),
            host_vb.get_unchecked_dtype(&scales_key, DType::F32)?,
        );
        let biases_key = format!("{base}.biases");
        map.insert(
            biases_key.clone(),
            host_vb.get_unchecked_dtype(&biases_key, DType::F32)?,
        );
    } else if candle_gen::quant::stored_ggml::stored_ggml_vb(vb, base)?.is_some() {
        let host_vb = vb.clone().set_device(Device::Cpu);
        map.insert(wkey.clone(), host_vb.get_unchecked_dtype(&wkey, DType::U8)?);
    } else {
        map.insert(wkey.clone(), vb.get_unchecked_dtype(&wkey, dtype)?);
    }
    Ok(())
}

pub struct GemmaEncoder {
    lm: CausalLm,
    device: Device,
}

impl GemmaEncoder {
    /// Build from a VarBuilder rooted at `language_model.model.` of a gemma-3-12b-it snapshot.
    pub fn new(vb: VarBuilder, cfg: &GemmaConfig) -> Result<Self> {
        let device = vb.device().clone();
        let dtype = DType::BF16;

        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(cfg.num_layers * 13 + 4);
        let mut native = HashMap::new();
        insert_proj(&mut map, &mut native, &vb, "embed_tokens", false, dtype)?;
        for i in 0..cfg.num_layers {
            let b = format!("layers.{i}");
            for norm in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "pre_feedforward_layernorm.weight",
                "post_feedforward_layernorm.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
            ] {
                let k = format!("{b}.{norm}");
                map.insert(k.clone(), vb.get_unchecked_dtype(&k, dtype)?);
            }
            for proj in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                insert_proj(
                    &mut map,
                    &mut native,
                    &vb,
                    &format!("{b}.{proj}"),
                    true,
                    dtype,
                )?;
            }
        }
        map.insert(
            "norm.weight".to_string(),
            vb.get_unchecked_dtype("norm.weight", dtype)?,
        );

        let llm_w = LlmWeights::from_map_with_native(map, native, device.clone());
        let model_cfg = to_llm_config(cfg);
        let opts = EncoderLoadOptions::encoder_only()
            .with_weight_prefix("")
            .with_prefer_dequant_forward(true);
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_w, "", model_cfg, None, dtype, &device, &opts,
        )
        .map_err(from_llm)?;

        Ok(Self { lm, device })
    }

    #[cfg(test)]
    fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        candle_gen::rope::apply_rope(x, cos, sin, &GEMMA_ROPE)
    }

    /// Additive causal + left-padding mask `[1,1,L,L]` bf16. `valid(i,j) = j<=i && mask01[j]`.
    fn causal_padding_mask(&self, mask01: &[u32], l: usize) -> Result<Tensor> {
        let mut data = vec![0f32; l * l];
        for i in 0..l {
            for j in 0..l {
                let valid = j <= i && mask01[j] != 0;
                data[i * l + j] = if valid { 0.0 } else { MASK_NEG };
            }
        }
        Tensor::from_vec(data, (1, 1, l, l), &self.device)?.to_dtype(DType::BF16)
    }

    /// Run the encoder over `input_ids` `[1,L]` (u32) + `mask01` (1 for valid, left-padded) → the
    /// **49 hidden states** `[1,L,3840]` (bf16).
    pub fn forward(&self, input_ids: &Tensor, mask01: &[u32]) -> Result<Vec<Tensor>> {
        let (_b, l) = input_ids.dims2()?;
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
}

/// sc-18763: pin exactly which Gemma hidden states [`GemmaEncoder::forward`] returns — the count
/// and which slot carries the final norm. The LTX caption feature extractor concatenates ALL
/// returned states (`flat_dim = hidden_size * (num_layers+1)`, `text_encoder.rs`'s
/// `normed_hidden`); an off-by-one here changes every downstream number by a small amount a smoke
/// render would not catch. Synthetic tiny weights only — no real Gemma checkpoint needed. Port of
/// the equivalent mlx-gen-ltx `gemma.rs` test module.
#[cfg(all(test, any(feature = "cuda", feature = "metal")))]
mod hidden_state_pinning_tests {
    use super::*;
    use candle_gen::testkit::tensor_max_abs_diff_f32;
    use std::collections::HashMap;

    fn device() -> Device {
        #[cfg(feature = "cuda")]
        {
            Device::new_cuda(0).expect("cuda device")
        }
        #[cfg(all(feature = "metal", not(feature = "cuda")))]
        {
            Device::new_metal(0).expect("metal device")
        }
    }

    fn tiny_cfg(num_layers: usize) -> GemmaConfig {
        GemmaConfig {
            num_layers,
            hidden_size: 8,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 4,
            intermediate_size: 8,
            rms_eps: 1e-6,
            rope_theta_global: 1_000_000.0,
            rope_theta_local: 10_000.0,
            sliding_window_pattern: 6,
            query_pre_attn_scalar: 4.0,
            vocab_size: 6,
        }
    }

    fn fill(n: usize, seed: f32) -> Vec<f32> {
        (0..n)
            .map(|i| ((i as f32 + seed) * 0.037).sin() * 0.1)
            .collect()
    }

    fn put(
        m: &mut HashMap<String, Tensor>,
        dev: &Device,
        key: &str,
        shape: (usize, usize),
        seed: f32,
    ) {
        let n = shape.0 * shape.1;
        let t = Tensor::from_vec(fill(n, seed), shape, dev).unwrap();
        m.insert(key.to_string(), t);
    }

    fn put1(m: &mut HashMap<String, Tensor>, dev: &Device, key: &str, n: usize, seed: f32) {
        let t = Tensor::from_vec(fill(n, seed), n, dev).unwrap();
        m.insert(key.to_string(), t);
    }

    fn tiny_tensors(cfg: &GemmaConfig, seed: f32, dev: &Device) -> HashMap<String, Tensor> {
        let mut m: HashMap<String, Tensor> = HashMap::new();
        put(
            &mut m,
            dev,
            "embed_tokens.weight",
            (cfg.vocab_size, cfg.hidden_size),
            seed,
        );
        for i in 0..cfg.num_layers {
            let b = format!("layers.{i}.");
            let s = seed + i as f32;
            put1(
                &mut m,
                dev,
                &format!("{b}input_layernorm.weight"),
                cfg.hidden_size,
                s + 1.0,
            );
            put1(
                &mut m,
                dev,
                &format!("{b}post_attention_layernorm.weight"),
                cfg.hidden_size,
                s + 2.0,
            );
            put1(
                &mut m,
                dev,
                &format!("{b}pre_feedforward_layernorm.weight"),
                cfg.hidden_size,
                s + 3.0,
            );
            put1(
                &mut m,
                dev,
                &format!("{b}post_feedforward_layernorm.weight"),
                cfg.hidden_size,
                s + 4.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}self_attn.q_proj.weight"),
                (cfg.num_heads * cfg.head_dim, cfg.hidden_size),
                s + 5.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}self_attn.k_proj.weight"),
                (cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size),
                s + 6.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}self_attn.v_proj.weight"),
                (cfg.num_kv_heads * cfg.head_dim, cfg.hidden_size),
                s + 7.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}self_attn.o_proj.weight"),
                (cfg.hidden_size, cfg.num_heads * cfg.head_dim),
                s + 8.0,
            );
            put1(
                &mut m,
                dev,
                &format!("{b}self_attn.q_norm.weight"),
                cfg.head_dim,
                s + 9.0,
            );
            put1(
                &mut m,
                dev,
                &format!("{b}self_attn.k_norm.weight"),
                cfg.head_dim,
                s + 10.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}mlp.gate_proj.weight"),
                (cfg.intermediate_size, cfg.hidden_size),
                s + 11.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}mlp.up_proj.weight"),
                (cfg.intermediate_size, cfg.hidden_size),
                s + 12.0,
            );
            put(
                &mut m,
                dev,
                &format!("{b}mlp.down_proj.weight"),
                (cfg.hidden_size, cfg.intermediate_size),
                s + 13.0,
            );
        }
        put1(&mut m, dev, "norm.weight", cfg.hidden_size, seed + 100.0);
        m
    }

    fn tiny_vb(cfg: &GemmaConfig, seed: f32, dev: &Device) -> VarBuilder<'static> {
        VarBuilder::from_tensors(tiny_tensors(cfg, seed, dev), DType::BF16, dev)
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn forward_returns_exactly_num_layers_plus_one_hidden_states() {
        let dev = device();
        for num_layers in [1usize, 2, 3, 5] {
            let cfg = tiny_cfg(num_layers);
            let vb = tiny_vb(&cfg, 0.0, &dev);
            let model = GemmaEncoder::new(vb, &cfg).unwrap();
            let ids = Tensor::from_vec(vec![0u32, 1, 2], (1, 3), &dev).unwrap();
            let hiddens = model.forward(&ids, &[1, 1, 1]).unwrap();
            assert_eq!(
                hiddens.len(),
                num_layers + 1,
                "num_layers={num_layers}: the LTX feature extractor concatenates ALL returned \
                 hidden states (flat_dim = hidden_size · (num_layers+1)); an off-by-one here \
                 silently drops or duplicates a layer's contribution with no visible failure in a \
                 smoke render"
            );
        }

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::forward_returns_exactly_num_layers_plus_one_hidden_states");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn hidden_state_zero_is_exactly_the_scaled_embedding_lookup() {
        let dev = device();
        let cfg = tiny_cfg(2);
        let vb = tiny_vb(&cfg, 0.0, &dev);
        let model = GemmaEncoder::new(vb, &cfg).unwrap();
        let ids = Tensor::from_vec(vec![3u32, 1], (1, 2), &dev).unwrap();
        let hiddens = model.forward(&ids, &[1, 1]).unwrap();

        let want = model.lm.embed(&ids).unwrap();
        assert!(
            tensor_max_abs_diff_f32(&hiddens[0], &want) < 5e-3,
            "hidden_states[0] must be exactly the scaled embedding lookup (index 0 pinning)"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::hidden_state_zero_is_exactly_the_scaled_embedding_lookup");
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn only_the_last_hidden_state_carries_the_final_norm() {
        let dev = device();
        let cfg = tiny_cfg(2);
        let ids = Tensor::from_vec(vec![0u32, 1], (1, 2), &dev).unwrap();

        let vb_a = tiny_vb(&cfg, 0.0, &dev);
        let model_a = GemmaEncoder::new(vb_a, &cfg).unwrap();
        let hiddens_a = model_a.forward(&ids, &[1, 1]).unwrap();

        let mut map_b = tiny_tensors(&cfg, 0.0, &dev);
        map_b.insert(
            "norm.weight".to_string(),
            Tensor::from_vec(vec![9.0f32; cfg.hidden_size], cfg.hidden_size, &dev).unwrap(),
        );
        let vb_b = VarBuilder::from_tensors(map_b, DType::BF16, &dev);
        let model_b = GemmaEncoder::new(vb_b, &cfg).unwrap();
        let hiddens_b = model_b.forward(&ids, &[1, 1]).unwrap();

        assert_eq!(hiddens_a.len(), hiddens_b.len());
        let last = hiddens_a.len() - 1;
        for i in 0..last {
            assert!(
                tensor_max_abs_diff_f32(&hiddens_a[i], &hiddens_b[i]) < 1e-6,
                "perturbing the FINAL norm changed hidden_states[{i}], which is not the final index"
            );
        }
        assert!(
            tensor_max_abs_diff_f32(&hiddens_a[last], &hiddens_b[last]) > 1e-3,
            "perturbing the FINAL norm must change the LAST hidden state (the final-norm slot)"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma::hidden_state_pinning_tests::only_the_last_hidden_state_carries_the_final_norm");
    }
}

/// SW-6129 route: `GemmaEncoder::apply_rope` is the shared `candle_gen::rope::apply_rope`; the
/// former private chain is the oracle.
#[cfg(test)]
mod rope_route_tests {
    use super::*;
    use candle_gen::candle_core::D;

    fn spread(shape: &[usize], seed: f32, dev: &Device) -> Tensor {
        let n: usize = shape.iter().product();
        let vals: Vec<f32> = (0..n)
            .map(|i| (i as f32 * 0.37 + seed).sin() * 1.9)
            .collect();
        Tensor::from_vec(vals, shape, dev).unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// The pre-SW-6129 `GemmaEncoder::apply_rope`, verbatim.
    fn former(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let in_dtype = x.dtype();
        let x = x.to_dtype(DType::F32)?;
        let half = x.dim(D::Minus1)? / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, half)?;
        let o1 = (x1.broadcast_mul(cos)? - x2.broadcast_mul(sin)?)?;
        let o2 = (x2.broadcast_mul(cos)? + x1.broadcast_mul(sin)?)?;
        Tensor::cat(&[&o1, &o2], D::Minus1)?.to_dtype(in_dtype)
    }

    /// `GemmaEncoder::rope_tables`' `[1, 1, L, D/2]` f32 tables (same formula; no encoder needed).
    fn tables(l: usize, d: usize, base: f64, dev: &Device) -> (Tensor, Tensor) {
        let half = d / 2;
        let (mut cos, mut sin) = (vec![0f32; l * half], vec![0f32; l * half]);
        for p in 0..l {
            for i in 0..half {
                let theta = p as f64 * base.powf(-(2.0 * i as f64) / d as f64);
                cos[p * half + i] = theta.cos() as f32;
                sin[p * half + i] = theta.sin() as f32;
            }
        }
        (
            Tensor::from_vec(cos, (1, 1, l, half), dev).unwrap(),
            Tensor::from_vec(sin, (1, 1, l, half), dev).unwrap(),
        )
    }

    #[test]
    fn apply_rope_matches_the_former_private_chain() {
        let dev = Device::Cpu;
        let (l, d) = (37usize, 256usize);
        let x32 = spread(&[2, 4, l, d], 0.3, &dev);
        let view32 = spread(&[2, l, 4, d], 1.1, &dev);
        for base in [10_000.0, 1_000_000.0] {
            let (cos, sin) = tables(l, d, base, &dev);
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                for x in [
                    x32.to_dtype(dtype).unwrap(),
                    view32.to_dtype(dtype).unwrap().transpose(1, 2).unwrap(),
                ] {
                    let got = GemmaEncoder::apply_rope(&x, &cos, &sin).unwrap();
                    let want = former(&x, &cos, &sin).unwrap();
                    assert_eq!((got.dims(), got.dtype()), (want.dims(), dtype));
                    assert_eq!(bits(&got), bits(&want), "{dtype:?} base {base}");
                }
            }
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).expect("CUDA device 0");
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ROPE_PATH.guard(Some(true));
        let (cos, sin) = tables(512, 256, 1_000_000.0, &dev);
        let q = spread(&[1, 8, 512, 256], 0.3, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let k = spread(&[1, 4, 512, 256], 0.9, &dev)
            .to_dtype(DType::BF16)
            .unwrap();
        let run = || -> Vec<Tensor> {
            vec![
                GemmaEncoder::apply_rope(&q, &cos, &sin).unwrap(),
                GemmaEncoder::apply_rope(&k, &cos, &sin).unwrap(),
            ]
        };
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let fused = run();
        let on = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (2, 0), "switch on: {on}");
        ROPE_PATH.set_enabled(Some(false));
        let start = ROPE_PATH.thread_counts();
        let reference = run();
        let off = ROPE_PATH.thread_counts().since(&start);
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(off.reference_for("disabled"), 2, "switch off: {off}");
        assert_eq!(fused.len(), reference.len());
        for (i, (f, r)) in fused.iter().zip(&reference).enumerate() {
            assert_eq!(f.dims(), r.dims());
            assert_eq!(f.dtype(), r.dtype());
            let (fb, rb) = (bits(f), bits(r));
            let mismatches = fb.iter().zip(&rb).filter(|(a, b)| a != b).count();
            assert_eq!(
                mismatches,
                0,
                "output {i}: fused differs from the reference in {mismatches} of {}",
                fb.len()
            );
        }
    }
}
