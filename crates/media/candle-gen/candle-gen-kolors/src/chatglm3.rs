//! ChatGLM3-6B forward — Kolors' text encoder.
//!
//! Backed by the shared [`candle_llm::models::CausalLm`] (`Architecture::ChatGlm3`, `TapPolicy`,
//! `EncoderLoadOptions::encoder_only().with_load_final_norm(false)`).
//!
//! - Half-dim interleaved RoPE (`rotary_dim = 64` of `head_dim = 128`, θ = 10000).
//! - Fused biased `query_key_value`, multi-query attention (32 Q / 2 KV groups), bias-less `dense`.
//! - Plain RMSNorm (eps 1e-5) + pre-norm residual SwiGLU (`dense_h_to_4h` → `dense_4h_to_h`).
//! - Kolors conditioning taps `hidden_states[-2]` (penultimate, layer-26 output) as context and
//!   `hidden_states[-1]` at the last sequence position as pooled — neither final-normed, so
//!   `encoder.final_layernorm` is never loaded.

use std::collections::HashMap;

use candle_gen::candle_core::{
    DType, Device, Error as CandleError, Result as CandleResult, Tensor,
};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::quant::MLX_GROUP_SIZE;
#[cfg(test)]
use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};

use candle_llm::config::{Architecture, ModelConfig};
use candle_llm::models::CausalLm;
use candle_llm::primitives::{AttnMask, Weights as LlmWeights};
use candle_llm::{EncoderLoadOptions, FinalNormPolicy, TapMaskMode, TapPolicy};

use crate::config::ChatGlmConfig;
use crate::tokenizer::KolorsTokens;

fn from_llm(err: candle_llm::Error) -> CandleError {
    CandleError::Msg(err.to_string())
}

fn to_llm_config(cfg: &ChatGlmConfig) -> ModelConfig {
    debug_assert_eq!(
        cfg.qkv_out(),
        cfg.num_heads * cfg.head_dim + 2 * cfg.num_kv_groups * cfg.head_dim
    );
    ModelConfig {
        hidden_size: cfg.hidden_size as i32,
        intermediate_size: cfg.ffn_hidden as i32,
        num_layers: cfg.num_layers,
        num_heads: cfg.num_heads as i32,
        num_kv_heads: cfg.num_kv_groups as i32,
        head_dim: cfg.head_dim as i32,
        vocab_size: cfg.vocab_size as i32,
        rms_norm_eps: cfg.rms_eps as f32,
        rope_theta: cfg.rope_base as f32,
        rope_scaling: None,
        tie_word_embeddings: false,
        architecture: Architecture::ChatGlm3,
        max_position_embeddings: 32768,
        quantization: None,
        moe: None,
        attn_logit_softcap: None,
        final_logit_softcap: None,
        query_pre_attn_scalar: None,
        partial_rotary_factor: cfg.rotary_dim as f32 / cfg.head_dim as f32,
        mla: None,
        yarn: None,
        mrope_section: None,
        uniform_sliding: None,
        gemma4: None,
        stored_overrides: Default::default(),
    }
}

/// Insert one projection or embedding (`{base}.weight`, optional `.bias`, or MLX packed
/// `.scales`/`.biases`, or stored GGML U8 blocks) from `vb` into `map`, host-staging packed
/// codecs for `candle-llm`.
fn insert_proj(
    map: &mut HashMap<String, Tensor>,
    native: &mut HashMap<
        String,
        std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>,
    >,
    vb: &VarBuilder,
    base: &str,
    with_bias: bool,
    allow_native: bool,
    dtype: DType,
) -> CandleResult<()> {
    let wkey = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    if allow_native {
        if let Some(op) = vb.native_linear_weight(&wkey)? {
            native.insert(wkey, op);
            if with_bias {
                let bkey = format!("{base}.bias");
                map.insert(bkey.clone(), vb.get_unchecked_dtype(&bkey, dtype)?);
            }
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
    if with_bias {
        let bkey = format!("{base}.bias");
        map.insert(bkey.clone(), vb.get_unchecked_dtype(&bkey, dtype)?);
    }
    Ok(())
}

/// The ChatGLM3-6B backbone used as the Kolors text encoder.
pub struct ChatGlmModel {
    lm: CausalLm,
    cfg: ChatGlmConfig,
    dtype: DType,
    device: Device,
}

impl ChatGlmModel {
    /// Build from the Kolors `text_encoder/` VarBuilder at the default MLX group size (64).
    pub fn new(cfg: ChatGlmConfig, vb: VarBuilder) -> CandleResult<Self> {
        Self::new_gs(cfg, vb, MLX_GROUP_SIZE)
    }

    /// Build from the Kolors `text_encoder/` VarBuilder (the `embedding.word_embeddings.*` /
    /// `encoder.layers.{i}.*` diffusers layout) at an explicit MLX packed `group_size` (sc-10819).
    /// `encoder.final_layernorm.*` is present in the snapshot but unused by Kolors conditioning,
    /// so it is not loaded.
    pub fn new_gs(cfg: ChatGlmConfig, vb: VarBuilder, _group_size: usize) -> CandleResult<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();

        let mut map: HashMap<String, Tensor> = HashMap::with_capacity(cfg.num_layers * 8 + 4);
        let mut native = HashMap::new();
        insert_proj(
            &mut map,
            &mut native,
            &vb,
            "embedding.word_embeddings",
            false,
            false,
            dtype,
        )?;
        for i in 0..cfg.num_layers {
            let b = format!("encoder.layers.{i}");
            for norm in ["input_layernorm.weight", "post_attention_layernorm.weight"] {
                let k = format!("{b}.{norm}");
                map.insert(k.clone(), vb.get_unchecked_dtype(&k, dtype)?);
            }
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{b}.self_attention.query_key_value"),
                true,
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{b}.self_attention.dense"),
                false,
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{b}.mlp.dense_h_to_4h"),
                false,
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{b}.mlp.dense_4h_to_h"),
                false,
                true,
                dtype,
            )?;
        }

        let llm_w = LlmWeights::from_map_with_native(map, native, device.clone());
        let model_cfg = to_llm_config(&cfg);
        let opts = EncoderLoadOptions::encoder_only()
            .with_load_final_norm(false)
            .with_prefer_dequant_forward(true);
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_w, "", model_cfg, None, dtype, &device, &opts,
        )
        .map_err(from_llm)?;

        Ok(Self {
            lm,
            cfg,
            dtype,
            device,
        })
    }

    /// Extract Kolors conditioning for one prompt: `(context [1, S, hidden], pooled [1, hidden])`.
    /// `context` = the penultimate hidden state (layer-26 output); `pooled` = the final hidden
    /// state at the **last sequence position**. Threads the tokenizer's left-padded `position_ids`
    /// into RoPE.
    pub fn encode_prompt(&self, tokens: &KolorsTokens) -> CandleResult<(Tensor, Tensor)> {
        let s = tokens.input_ids.len();
        let hidden = self.cfg.hidden_size;
        let ids = Tensor::from_vec(tokens.input_ids.clone(), (1, s), &self.device)?;
        let mask = self.causal_padding_mask(&tokens.attention_mask, s, self.dtype)?;
        let positions: Vec<i32> = tokens.position_ids.iter().map(|&p| p as i32).collect();

        let policy = if self.cfg.num_layers >= 2 {
            TapPolicy::blocks(vec![self.cfg.num_layers - 2, self.cfg.num_layers - 1])
        } else {
            TapPolicy::hidden_states(vec![0, self.cfg.num_layers])
        }
        .with_final_norm(FinalNormPolicy::None)
        .with_mask_mode(TapMaskMode::Explicit);

        let taps = self
            .lm
            .encode_taps_at(&ids, &positions, AttnMask::Additive(&mask), &policy)
            .map_err(from_llm)?
            .into_list()
            .map_err(from_llm)?;

        let context = taps[0].clone();
        let pooled = taps[1]
            .narrow(1, s - 1, 1)?
            .squeeze(1)?
            .reshape((1, hidden))?;
        Ok((context, pooled))
    }

    /// Test-only: whether every GLM projection (qkv / dense / h_to_4h / h4_to_h) across every
    /// layer loaded packed — i.e. a pre-quantized MLX tier was detected (sc-10819).
    #[cfg(test)]
    pub(crate) fn all_projections_packed(&self) -> bool {
        self.lm.is_quantized()
    }

    #[cfg(test)]
    fn rope_tables(&self, positions: &[i64], dtype: DType) -> CandleResult<(Tensor, Tensor)> {
        glm_rope_tables(&self.cfg, positions, dtype, &self.device)
    }

    /// Additive `[1, 1, s, s]` mask in `dtype` (B==1), mirroring the reference `get_masks`: a real
    /// query row `i` attends key `j` iff causal (`j ≤ i`) and the key is not padding; a padding
    /// query row attends everything (so its hidden state is deterministic).
    fn causal_padding_mask(
        &self,
        attention_mask: &[u32],
        s: usize,
        dtype: DType,
    ) -> CandleResult<Tensor> {
        let data = causal_padding_data(attention_mask, 1, s);
        Tensor::from_vec(data, (1, 1, s, s), &self.device)?.to_dtype(dtype)
    }
}

/// Flat `[b·s·s]` additive-mask data: for each batch row, query `i` is masked off key `j` (value
/// `-1e30`) unless that row's own padding allows it (causal AND non-pad key, OR a pad query). Pure
/// (no device), so the per-row mask logic is unit-testable. Assumes `m.len() == b·s`.
fn causal_padding_data(m: &[u32], b: usize, s: usize) -> Vec<f32> {
    let neg = -1e30f32;
    let mut data = vec![0f32; b * s * s];
    for bi in 0..b {
        let row = &m[bi * s..(bi + 1) * s];
        for i in 0..s {
            let pad_query = row[i] == 0;
            for j in 0..s {
                let allowed = pad_query || (j <= i && row[j] != 0);
                if !allowed {
                    data[(bi * s + i) * s + j] = neg;
                }
            }
        }
    }
    data
}

#[cfg(test)]
fn glm_rope_spec(rotary_dim: usize) -> RopeSpec {
    RopeSpec::interleaved(RopeLayout::Bshd)
        .with_math(RopeMath::Native)
        .with_rotary_dim(rotary_dim)
}

#[cfg(test)]
fn glm_rope_tables(
    cfg: &ChatGlmConfig,
    positions: &[i64],
    dtype: DType,
    device: &Device,
) -> CandleResult<(Tensor, Tensor)> {
    let half = cfg.rotary_dim / 2;
    let rot = cfg.rotary_dim as f64;
    let inv_freq: Vec<f32> = (0..half)
        .map(|j| (1.0 / cfg.rope_base.powf((2 * j) as f64 / rot)) as f32)
        .collect();
    let seq = positions.len();
    let mut freqs = Vec::with_capacity(seq * half);
    for &p in positions {
        for &f in &inv_freq {
            freqs.push(p as f32 * f);
        }
    }
    let freqs = Tensor::from_vec(freqs, (1, seq, 1, half), device)?.to_dtype(dtype)?;
    Ok((freqs.cos()?, freqs.sin()?))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tokenizer::KolorsTokens;
    use candle_gen::candle_core::safetensors::MmapedSafetensors;
    use candle_gen::candle_core::DType;
    use candle_gen::testkit::tensor_cosine;
    use std::collections::HashMap;

    const GS: usize = 64;

    fn tiny_cfg() -> ChatGlmConfig {
        ChatGlmConfig {
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_groups: 2,
            head_dim: 16,
            ffn_hidden: 64,
            rms_eps: 1e-5,
            rope_base: 10_000.0,
            rotary_dim: 8,
            vocab_size: 64,
        }
    }

    fn grid(out_f: usize, in_f: usize) -> Vec<f32> {
        let codes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 5 + 3) % 16) as u8)
            .collect();
        let gpr = in_f / GS;
        let scale = |g: usize| 0.03125 * (g as f32 + 1.0);
        let bias = |g: usize| -0.25 - 0.1 * g as f32;
        (0..out_f * in_f)
            .map(|i| {
                let (row, col) = (i / in_f, i % in_f);
                let g = row * gpr + col / GS;
                scale(g) * codes[i] as f32 + bias(g)
            })
            .collect()
    }

    fn pack(map: &mut HashMap<String, Tensor>, base: &str, out_f: usize, in_f: usize, bias: bool) {
        let dev = Device::Cpu;
        let codes: Vec<u8> = (0..out_f * in_f)
            .map(|i| ((i * 5 + 3) % 16) as u8)
            .collect();
        let words: Vec<u32> = codes
            .chunks_exact(8)
            .map(|c| {
                c.iter()
                    .enumerate()
                    .fold(0u32, |acc, (i, &q)| acc | ((q as u32 & 0xF) << (4 * i)))
            })
            .collect();
        let groups = out_f * in_f / GS;
        let scales: Vec<f32> = (0..groups).map(|g| 0.03125 * (g as f32 + 1.0)).collect();
        let biases: Vec<f32> = (0..groups).map(|g| -0.25 - 0.1 * g as f32).collect();
        let gpr = in_f / GS;
        map.insert(
            format!("{base}.weight"),
            Tensor::from_vec(words, (out_f, in_f / 8), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.scales"),
            Tensor::from_vec(scales, (out_f, gpr), &dev).unwrap(),
        );
        map.insert(
            format!("{base}.biases"),
            Tensor::from_vec(biases, (out_f, gpr), &dev).unwrap(),
        );
        if bias {
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((out_f,), DType::F32, &dev).unwrap(),
            );
        }
    }

    fn dense_lin(
        map: &mut HashMap<String, Tensor>,
        base: &str,
        out_f: usize,
        in_f: usize,
        bias: bool,
    ) {
        let dev = Device::Cpu;
        map.insert(
            format!("{base}.weight"),
            Tensor::from_vec(grid(out_f, in_f), (out_f, in_f), &dev).unwrap(),
        );
        if bias {
            map.insert(
                format!("{base}.bias"),
                Tensor::zeros((out_f,), DType::F32, &dev).unwrap(),
            );
        }
    }

    fn build_checkpoint(cfg: &ChatGlmConfig, packed: bool) -> HashMap<String, Tensor> {
        let dev = Device::Cpu;
        let mut m = HashMap::new();
        let h = cfg.hidden_size;
        m.insert(
            "embedding.word_embeddings.weight".into(),
            Tensor::from_vec(grid(cfg.vocab_size, h), (cfg.vocab_size, h), &dev).unwrap(),
        );
        let attn_out = cfg.num_heads * cfg.head_dim;
        let put = |m: &mut HashMap<String, Tensor>, base: &str, o: usize, i: usize, b: bool| {
            if packed {
                pack(m, base, o, i, b);
            } else {
                dense_lin(m, base, o, i, b);
            }
        };
        for l in 0..cfg.num_layers {
            let p = format!("encoder.layers.{l}");
            m.insert(
                format!("{p}.input_layernorm.weight"),
                Tensor::ones((h,), DType::F32, &dev).unwrap(),
            );
            m.insert(
                format!("{p}.post_attention_layernorm.weight"),
                Tensor::ones((h,), DType::F32, &dev).unwrap(),
            );
            put(
                &mut m,
                &format!("{p}.self_attention.query_key_value"),
                cfg.qkv_out(),
                h,
                true,
            );
            put(
                &mut m,
                &format!("{p}.self_attention.dense"),
                h,
                attn_out,
                false,
            );
            put(
                &mut m,
                &format!("{p}.mlp.dense_h_to_4h"),
                2 * cfg.ffn_hidden,
                h,
                false,
            );
            put(
                &mut m,
                &format!("{p}.mlp.dense_4h_to_h"),
                h,
                cfg.ffn_hidden,
                false,
            );
        }
        m
    }

    fn vb_from_map(
        tmp: &tempfile::TempDir,
        map: HashMap<String, Tensor>,
        tag: &str,
    ) -> (VarBuilder<'static>, std::path::PathBuf) {
        let tmp = tmp.path().join(format!("sc10819_glm_{tag}.safetensors"));
        candle_gen::candle_core::safetensors::save(&map, &tmp).unwrap();
        // SAFETY: just-written file, untouched for the test's lifetime.
        let st = unsafe { MmapedSafetensors::new(&tmp).unwrap() };
        let vb = VarBuilder::from_backend(Box::new(st), DType::F32, Device::Cpu);
        (vb, tmp)
    }

    fn tiny_tokens(cfg: &ChatGlmConfig) -> KolorsTokens {
        let s = 5usize;
        let input_ids: Vec<u32> = (0..s as u32).map(|i| i % cfg.vocab_size as u32).collect();
        let attention_mask = vec![0u32, 1, 1, 1, 1];
        let position_ids: Vec<i64> = vec![0, 0, 1, 2, 3];
        KolorsTokens {
            input_ids,
            attention_mask,
            position_ids,
        }
    }

    #[test]
    fn packed_detect_fires_on_chatglm_layout() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_cfg();
        let (vb_p, tmp_p) = vb_from_map(&tmp, build_checkpoint(&cfg, true), "detect_packed");
        let packed = ChatGlmModel::new_gs(cfg, vb_p, GS).unwrap();
        assert!(
            packed.all_projections_packed(),
            "every GLM projection must load packed on a `.scales` checkpoint"
        );
        let (vb_d, tmp_d) = vb_from_map(&tmp, build_checkpoint(&cfg, false), "detect_dense");
        let dense = ChatGlmModel::new_gs(cfg, vb_d, GS).unwrap();
        assert!(
            !dense.all_projections_packed(),
            "a dense (no `.scales`) checkpoint must fall back to dense Linears"
        );
        std::fs::remove_file(&tmp_p).ok();
        std::fs::remove_file(&tmp_d).ok();
    }

    #[test]
    fn generated_conditioning_matches_bf16_activation_dtype() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_cfg();
        let (vb, checkpoint) =
            vb_from_map(&tmp, build_checkpoint(&cfg, false), "bf16_conditioning");
        let model = ChatGlmModel::new_gs(cfg, vb, GS).unwrap();
        let tokens = tiny_tokens(&cfg);

        let (cos, sin) = model
            .rope_tables(&tokens.position_ids, DType::BF16)
            .unwrap();
        let mask = model
            .causal_padding_mask(&tokens.attention_mask, tokens.input_ids.len(), DType::BF16)
            .unwrap();
        assert_eq!(cos.dtype(), DType::BF16);
        assert_eq!(sin.dtype(), DType::BF16);
        assert_eq!(mask.dtype(), DType::BF16);

        let activation = Tensor::ones(cos.shape(), DType::BF16, &Device::Cpu).unwrap();
        assert_eq!(activation.broadcast_mul(&cos).unwrap().dtype(), DType::BF16);
        let scores = Tensor::zeros(
            (1, 1, tokens.input_ids.len(), tokens.input_ids.len()),
            DType::BF16,
            &Device::Cpu,
        )
        .unwrap();
        assert_eq!(scores.broadcast_add(&mask).unwrap().dtype(), DType::BF16);

        std::fs::remove_file(checkpoint).ok();
    }

    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn packed_vs_dense_encode_parity() {
        let tmp = tempfile::tempdir().unwrap();
        let cfg = tiny_cfg();
        let (vb_p, tmp_p) = vb_from_map(&tmp, build_checkpoint(&cfg, true), "parity_packed");
        let (vb_d, tmp_d) = vb_from_map(&tmp, build_checkpoint(&cfg, false), "parity_dense");
        let packed = ChatGlmModel::new_gs(cfg, vb_p, GS).unwrap();
        let dense = ChatGlmModel::new_gs(cfg, vb_d, GS).unwrap();
        assert!(packed.all_projections_packed());
        assert!(!dense.all_projections_packed());

        let toks = tiny_tokens(&cfg);
        let (ctx_p, pooled_p) = packed.encode_prompt(&toks).unwrap();
        let (ctx_d, pooled_d) = dense.encode_prompt(&toks).unwrap();
        assert_eq!(ctx_p.dims(), ctx_d.dims());
        let c_ctx = tensor_cosine(&ctx_p, &ctx_d) as f32;
        let c_pooled = tensor_cosine(&pooled_p, &pooled_d) as f32;
        assert!(c_ctx > 0.99999, "packed vs dense context cosine {c_ctx:.6}");
        assert!(
            c_pooled > 0.99999,
            "packed vs dense pooled cosine {c_pooled:.6}"
        );

        std::fs::remove_file(&tmp_p).ok();
        std::fs::remove_file(&tmp_d).ok();

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED chatglm3::tests::packed_vs_dense_encode_parity");
    }

    #[test]
    fn causal_padding_data_uses_per_row_padding() {
        let s = 3;
        let m = [1u32, 1, 1, /* row 1 */ 0, 1, 1];
        let data = causal_padding_data(&m, 2, s);
        let neg = -1e30f32;
        let at = |bi: usize, i: usize, j: usize| data[(bi * s + i) * s + j];

        assert_eq!(at(0, 0, 1), neg);
        assert_eq!(at(0, 1, 0), 0.0);

        assert_eq!(at(1, 1, 0), neg);
        assert_eq!(at(1, 1, 1), 0.0);
        assert_ne!(at(0, 1, 0), at(1, 1, 0));

        assert_eq!(at(1, 0, 0), 0.0);
        assert_eq!(at(1, 0, 2), 0.0);
        assert_ne!(at(0, 0, 2), at(1, 0, 2));
    }
}

/// SW-6129: GLM's partial interleaved RoPE is the shared `candle_gen::rope::apply_rope`.
#[cfg(test)]
mod sw6129_rope_route_tests {
    use super::*;

    fn values(dims: &[usize], seed: u64, device: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 4.0 - 2.0) as f32
            })
            .collect();
        Tensor::from_vec(v, dims, device).unwrap()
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

    fn former_apply(rot: usize, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let (b, s, h, d) = x.dims4().unwrap();
        let half = rot / 2;
        let x_rot = x.narrow(3, 0, rot).unwrap();
        let x_pass = x.narrow(3, rot, d - rot).unwrap();
        let xr = x_rot.reshape((b, s, h, half, 2)).unwrap();
        let x0 = xr.narrow(4, 0, 1).unwrap().squeeze(4).unwrap();
        let x1 = xr.narrow(4, 1, 1).unwrap().squeeze(4).unwrap();
        let out0 = (x0.broadcast_mul(cos).unwrap() - x1.broadcast_mul(sin).unwrap()).unwrap();
        let out1 = (x1.broadcast_mul(cos).unwrap() + x0.broadcast_mul(sin).unwrap()).unwrap();
        let rotated = Tensor::stack(&[&out0, &out1], 4)
            .unwrap()
            .reshape((b, s, h, rot))
            .unwrap();
        Tensor::cat(&[&rotated, &x_pass], 3).unwrap()
    }

    #[test]
    fn shared_rope_route_matches_the_former_private_chain() {
        let cfg = ChatGlmConfig::chatglm3_6b();
        let positions: Vec<i64> = vec![0, 0, 0, 1, 2, 3, 4, 5, 6];
        let s = positions.len();
        let qkv32 = values(&[2, s, 6, cfg.head_dim], 7, &Device::Cpu);
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (cos, sin) = glm_rope_tables(&cfg, &positions, dtype, &Device::Cpu).unwrap();
            let qkv = qkv32.to_dtype(dtype).unwrap();
            let q = qkv.narrow(2, 0, 4).unwrap();
            let spec = glm_rope_spec(cfg.rotary_dim);
            let got = candle_gen::rope::apply_rope(&q, &cos, &sin, &spec).unwrap();
            let want = former_apply(cfg.rotary_dim, &q, &cos, &sin);
            assert_eq!(got.dtype(), dtype);
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ROPE_PATH.guard(Some(true));
        let cfg = ChatGlmConfig::chatglm3_6b();
        let positions: Vec<i64> = (0..256).collect();
        let (cos, sin) = glm_rope_tables(&cfg, &positions, DType::F32, &dev).unwrap();
        let qkv = values(&[1, 256, 36, cfg.head_dim], 3, &dev);
        let (q, k) = (qkv.narrow(2, 0, 32).unwrap(), qkv.narrow(2, 32, 2).unwrap());
        let spec = glm_rope_spec(cfg.rotary_dim);
        let rot = |x: &Tensor| candle_gen::rope::apply_rope(x, &cos, &sin, &spec).unwrap();
        let run = || {
            Tensor::cat(
                &[
                    rot(&q).flatten_all().unwrap(),
                    rot(&k).flatten_all().unwrap(),
                ],
                0,
            )
            .unwrap()
        };
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let fused = run();
        let on = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (2, 0), "{on}");
        ROPE_PATH.set_enabled(Some(false));
        let start = ROPE_PATH.thread_counts();
        let reference = run();
        let off = ROPE_PATH.thread_counts().since(&start);
        assert_eq!(off.reference_for("disabled"), 2, "{off}");
        ROPE_PATH.set_enabled(Some(true));
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!("kolors chatglm3 apply_rope (f32, fused-QKV views, rotary 64/128): {mismatches} of {} elements differ; on {on}, off {off}", f.len());
        assert_eq!(mismatches, 0);
    }
}
