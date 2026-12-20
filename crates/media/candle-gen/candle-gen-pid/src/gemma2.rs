//! Gemma-2-2B-IT decoder — PiD's and SANA's caption text encoder, backed by
//! [`candle_llm::CausalLm`] + [`candle_llm::TapPolicy`].
//!
//! Port of HF `Gemma2Model` (the `.get_decoder()` stack PiD/SANA loads: embedding → 26
//! norm-sandwich decoder layers → final RMSNorm → last-hidden `[B, L, 2304]`; no `lm_head` /
//! final-logit-softcap needed). Faithful port of `mlx-gen-pid`'s `gemma2.rs` in candle idioms;
//! runs f32.

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::{CandleError, Result, Weights};
use candle_llm::config::{Architecture, ModelConfig};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, TapCombine, TapMaskMode, TapPolicy,
};

fn from_llm(e: candle_llm::Error) -> CandleError {
    match e {
        candle_llm::Error::Candle(c) => CandleError::Candle(c),
        candle_llm::Error::Unsupported(m) => CandleError::Unsupported(m),
        candle_llm::Error::Canceled => CandleError::Canceled,
        other => CandleError::Msg(format!("gemma2: {other}")),
    }
}

/// Gemma-2 decoder configuration.
#[derive(Debug, Clone)]
pub struct Gemma2Config {
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub rope_theta: f32,
    pub attn_softcap: f32,
    pub query_pre_attn_scalar: f32,
    pub rms_eps: f32,
}

impl Gemma2Config {
    /// The released `gemma-2-2b-it` config.
    pub fn gemma_2_2b() -> Self {
        Self {
            hidden_size: 2304,
            num_layers: 26,
            num_heads: 8,
            num_kv_heads: 4,
            head_dim: 256,
            intermediate_size: 9216,
            rope_theta: 10000.0,
            attn_softcap: 50.0,
            query_pre_attn_scalar: 256.0,
            rms_eps: 1e-6,
        }
    }

    fn to_llm_config(&self, vocab_size: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_layers: self.num_layers.max(0) as usize,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size: vocab_size as i32,
            rms_norm_eps: self.rms_eps,
            rope_theta: self.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: true,
            architecture: Architecture::Gemma2,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: Some(self.attn_softcap),
            final_logit_softcap: None,
            query_pre_attn_scalar: Some(self.query_pre_attn_scalar.round() as i32),
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            uniform_sliding: Some(Box::new(
                candle_llm::config::UniformSlidingAttention::gemma2(self.num_layers.max(0) as usize),
            )),
            gemma4: None,
            stored_overrides: Default::default(),
        }
    }
}

/// Validate the full Gemma affine tier before building any layer. SANA publishes this component as
/// one coherent q4 or q8 tier: allowing one missing sidecar to fall through to a dense `Linear`
/// would interpret U32 codes as weights and fail only after the expensive pipeline has started.
///
/// A Candle-native stored-GGML component (SW-7285) whose marker declares its widths (`declared`:
/// `bits` plus any `overrides`) is judged by that declaration through the shared rule — every
/// stored block admitted, each override's count matched — and is its declared tier; without one
/// every stored projection must agree.
fn validate_packed_tier(
    w: &Weights,
    prefix: &str,
    cfg: &Gemma2Config,
    declared: Option<&candle_gen::quant::stored_ggml::StoredGgmlWidths>,
) -> Result<Option<usize>> {
    const GROUP: usize = 64;
    const TARGETS: [&str; 7] = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let bases = (0..cfg.num_layers).flat_map(|index| {
        TARGETS
            .iter()
            .map(move |tail| format!("{prefix}layers.{index}.{tail}"))
    });
    use candle_gen::quant::stored_ggml::{stored_ggml_bits, stored_ggml_storage};
    let bases = bases.collect::<Vec<_>>();
    // A Candle-native GGML tier (SW-7285) stores a projection as ONE `{base}.weight` of GGML blocks
    // (`U8 [out, in / 32, block_bytes]`) — the packed equivalent of the affine triple.
    let packed = bases.iter().any(|base| {
        w.contains(&format!("{base}.scales"))
            || w.is_affine_codes(&format!("{base}.weight"))
            || stored_ggml_storage(w, base).is_some()
    });
    if !packed {
        return Ok(None);
    }
    if let Some(widths) = declared {
        candle_gen::quant::stored_ggml::admit_weights(widths, w, "Gemma packed tier")?;
    }

    let mut bits = None;
    for base in bases {
        let weight_key = format!("{base}.weight");
        let scales_key = format!("{base}.scales");
        let biases_key = format!("{base}.biases");
        if let Some((dtype, ..)) = stored_ggml_storage(w, &base) {
            if w.contains(&scales_key) || w.contains(&biases_key) {
                return Err(CandleError::Msg(format!(
                    "Gemma packed tier stores {base} as GGML blocks and also carries affine parts — \
                     a tier stores a projection one way, never both"
                )));
            }
            let block_bits = stored_ggml_bits(dtype).ok_or_else(|| {
                CandleError::Msg(format!(
                    "Gemma packed tier stores {base} as unsupported {dtype:?} blocks"
                ))
            })?;
            // Admitted above against the declaration, whose tier it then is.
            let this_bits = declared.map_or(block_bits, |widths| widths.bits());
            if bits.is_some_and(|expected| expected != this_bits) {
                return Err(CandleError::Msg(format!(
                    "Gemma packed tier mixes Q{} and Q{this_bits} projections; select one coherent \
                     Q4 or Q8 tier",
                    bits.unwrap_or_default()
                )));
            }
            bits = Some(this_bits);
            continue;
        }
        for key in [&weight_key, &scales_key, &biases_key] {
            if !w.contains(key) {
                return Err(CandleError::Msg(format!(
                    "Gemma packed tier is incomplete: missing {key}; every attention/MLP projection \
                     must carry group-{GROUP} MLX weight/scales/biases parts"
                )));
            }
        }
        let weight = w.require(&weight_key)?;
        let scales = w.require(&scales_key)?;
        let biases = w.require(&biases_key)?;
        if weight.dtype() != DType::U32 || scales.dims2()? != biases.dims2()? {
            return Err(CandleError::Msg(format!(
                "Gemma packed tier has invalid affine parts for {base}: expected U32 weight and equal rank-2 scales/biases"
            )));
        }
        let (out, packed_cols) = weight.dims2()?;
        let (scale_out, scale_cols) = scales.dims2()?;
        if out != scale_out || scale_cols == 0 {
            return Err(CandleError::Msg(format!(
                "Gemma packed tier has invalid group-{GROUP} geometry for {base}"
            )));
        }
        let this_bits = candle_gen::quant::mlx_packed_bits_gs(packed_cols, scale_cols, GROUP);
        if !matches!(this_bits, 4 | 8) {
            return Err(CandleError::Msg(format!(
                "Gemma packed tier has unsupported Q{this_bits} layout for {base}; expected Q4 or Q8 group-{GROUP}"
            )));
        }
        if let Some(expected) = bits {
            if expected != this_bits {
                return Err(CandleError::Msg(format!(
                    "Gemma packed tier mixes Q{expected} and Q{this_bits} projections; select one coherent Q4 or Q8 tier"
                )));
            }
        } else {
            bits = Some(this_bits);
        }
    }
    Ok(bits)
}

/// The Gemma-2 decoder (caption encoder).
pub struct Gemma2 {
    lm: CausalLm,
    cfg: Gemma2Config,
    device: Device,
}

impl Gemma2 {
    /// `prefix` is `"model."` for the HF checkpoint layout.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Gemma2Config) -> Result<Self> {
        Self::from_weights_declared(w, prefix, cfg, None)
    }

    /// [`Self::from_weights`] for a Candle-native stored-GGML component whose marker declares its
    /// widths (`quantization.bits` plus any `overrides`, SW-7285;
    /// [`candle_gen::quant::stored_ggml::StoredGgmlWidths::from_component_dir`]).
    pub fn from_weights_declared(
        w: &Weights,
        prefix: &str,
        cfg: &Gemma2Config,
        declared: Option<&candle_gen::quant::stored_ggml::StoredGgmlWidths>,
    ) -> Result<Self> {
        validate_packed_tier(w, prefix, cfg, declared)?;
        let trimmed = prefix.trim_end_matches('.');
        let dot_prefix = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}.")
        };
        let embed_key = format!("{dot_prefix}embed_tokens.weight");
        let embed = w.require(&embed_key)?;
        let vocab_size = embed.dim(0)?;
        let device = w
            .host_packed_target()
            .cloned()
            .unwrap_or_else(|| embed.device().clone());

        let mut map = HashMap::new();
        let mut native = HashMap::new();
        for key in w.keys() {
            if dot_prefix.is_empty() || key.starts_with(&dot_prefix) {
                if let Some(base) = key.strip_suffix(".weight") {
                    if !base.ends_with("embed_tokens")
                        && !base.ends_with("norm")
                        && !base.ends_with("layernorm")
                    {
                        if let Some(op) = w
                            .native_linear(base, false)?
                            .and_then(|l| l.native_weight())
                        {
                            native.insert(key.clone(), op);
                            continue;
                        }
                    }
                }
                map.insert(key.clone(), w.require(key)?);
            }
        }
        let llm_w = LlmWeights::from_map_with_native(map, native, device.clone());
        let options = EncoderLoadOptions::encoder_only()
            .with_weight_prefix(trimmed)
            .with_prefer_dequant_forward(true);
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_w,
            trimmed,
            cfg.to_llm_config(vocab_size),
            None,
            DType::F32,
            &device,
            &options,
        )
        .map_err(from_llm)?;

        Ok(Self {
            lm,
            cfg: cfg.clone(),
            device,
        })
    }

    /// The device the encoder's weights live on (so callers build `ids`/`mask` tensors there).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// `ids`: `[B, L]` (u32). `pad_mask`: optional `[B, L]` (1 = real, 0 = pad). Returns the
    /// last-hidden states `[B, L, hidden]` (f32).
    pub fn forward(&self, ids: &Tensor, pad_mask: Option<&Tensor>) -> Result<Tensor> {
        let (b, l) = ids.dims2()?;
        if self.cfg.num_layers == 0 {
            let mut cache = self.lm.new_cache();
            let mut states = self
                .lm
                .hidden_states_with_mask(ids, &mut cache, 0, AttnMask::Causal)
                .map_err(from_llm)?;
            return states
                .pop()
                .ok_or_else(|| CandleError::Msg("gemma2: empty hidden-states stack".into()));
        }

        match pad_mask {
            None => {
                let policy = TapPolicy::final_hidden()
                    .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
                    .with_combine(TapCombine::Single)
                    .with_mask_mode(TapMaskMode::Causal);
                self.lm
                    .encode_taps(ids, AttnMask::Causal, &policy)
                    .and_then(|out| out.into_single())
                    .map_err(from_llm)
            }
            Some(pm) => {
                let mask = self.causal_mask(b, l, Some(pm))?;
                let policy = TapPolicy::final_hidden()
                    .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
                    .with_combine(TapCombine::Single)
                    .with_mask_mode(TapMaskMode::CausalWithPadding);
                self.lm
                    .encode_taps(ids, AttnMask::Additive(&mask), &policy)
                    .and_then(|out| out.into_single())
                    .map_err(from_llm)
            }
        }
    }

    /// Additive `[B,1,L,L]` causal mask (0 where a query may attend, large-negative otherwise),
    /// optionally also masking padding keys (`pad_mask[b,j]==0`).
    fn causal_mask(&self, b: usize, l: usize, pad_mask: Option<&Tensor>) -> Result<Tensor> {
        let neg = -1e9f32;
        let mut m = vec![0f32; l * l];
        for i in 0..l {
            for j in 0..l {
                if j > i {
                    m[i * l + j] = neg;
                }
            }
        }
        let causal = Tensor::from_vec(m, (1, 1, l, l), &self.device)?;
        match pad_mask {
            None => Ok(causal),
            Some(pm) => {
                // pad_mask [B,L] (1 real / 0 pad) -> additive key mask [B,1,1,L]
                let pad = pm.to_dtype(DType::F32)?.reshape((b, 1, 1, l))?;
                // (1 - pad) * neg
                let key_add = ((1.0 - pad)? * neg as f64)?;
                Ok(causal.broadcast_add(&key_add)?)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::quant::{pack_mlx_affine, MLX_GROUP_SIZE};
    use std::collections::HashMap;

    #[test]
    fn sana_gemma_q4_and_q8_projection_parts_never_take_the_dense_loader() {
        let dev = Device::Cpu;
        let cfg = Gemma2Config {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
            intermediate_size: 64,
            rope_theta: 10_000.0,
            attn_softcap: 50.0,
            query_pre_attn_scalar: 64.0,
            rms_eps: 1e-6,
        };
        let dense = Tensor::from_vec(
            (0..64 * 64)
                .map(|index| (index % 64) as f32 / 64.0)
                .collect::<Vec<_>>(),
            (64, 64),
            &dev,
        )
        .unwrap();
        let norm = Tensor::zeros((64,), DType::F32, &dev).unwrap();
        let targets = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ];
        for bits in [4, 8] {
            let mut map = HashMap::new();
            map.insert("model.embed_tokens.weight".into(), dense.clone());
            map.insert("model.norm.weight".into(), norm.clone());
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                map.insert(format!("model.layers.0.{n}.weight"), norm.clone());
            }
            for tail in targets {
                let base = format!("model.layers.0.{tail}");
                let (wq, scales, biases) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
                map.insert(format!("{base}.weight"), wq);
                map.insert(format!("{base}.scales"), scales);
                map.insert(format!("{base}.biases"), biases);
            }
            let gemma = Gemma2::from_weights(&Weights::from_map(map), "model.", &cfg).unwrap();
            assert!(
                gemma.lm.is_quantized(),
                "SANA Gemma Q{bits} projections must load from packed parts, never dense"
            );
        }
    }

    #[test]
    fn orphaned_sana_gemma_u32_codes_fail_before_layer_construction() {
        let dev = Device::Cpu;
        let cfg = Gemma2Config {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
            intermediate_size: 64,
            rope_theta: 10_000.0,
            attn_softcap: 50.0,
            query_pre_attn_scalar: 64.0,
            rms_eps: 1e-6,
        };
        let dense = Tensor::zeros((1, 64), DType::F32, &dev).unwrap();
        let (wq, _, _) = pack_mlx_affine(&dense, 4, MLX_GROUP_SIZE).unwrap();
        let mut map = HashMap::new();
        map.insert("layers.0.self_attn.q_proj.weight".into(), wq);
        let error = validate_packed_tier(&Weights::from_map(map), "", &cfg, None)
            .expect_err("orphaned U32 Gemma codes must fail before construction")
            .to_string();
        assert!(error.contains("packed tier is incomplete"), "got: {error}");
    }

    /// SW-7285: a Candle-native GGML Gemma tier (stored blocks, no affine parts) validates at the
    /// width its blocks encode — including beside MLX triples of the same width — while a mixed
    /// width or a both-forms projection is refused. Construction-free.
    #[test]
    fn stored_ggml_gemma_projections_validate_at_their_block_width() {
        let dev = Device::Cpu;
        let cfg = Gemma2Config {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
            intermediate_size: 64,
            rope_theta: 10_000.0,
            attn_softcap: 50.0,
            query_pre_attn_scalar: 64.0,
            rms_eps: 1e-6,
        };
        let targets = [
            "self_attn.q_proj",
            "self_attn.k_proj",
            "self_attn.v_proj",
            "self_attn.o_proj",
            "mlp.gate_proj",
            "mlp.up_proj",
            "mlp.down_proj",
        ];
        let dense = Tensor::zeros((2, 64), DType::F32, &dev).unwrap();
        let stored = |bits: usize| {
            let (wq, s, b) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
            let qt =
                candle_gen::quant::repack_packed_weight_uncached(&wq, &s, &b, MLX_GROUP_SIZE, &dev)
                    .unwrap();
            candle_gen::candle_layers::llm_projection::to_ggml_block_tensor(&qt).unwrap()
        };
        for bits in [4usize, 8] {
            let mut map = HashMap::new();
            for (i, tail) in targets.iter().enumerate() {
                let base = format!("layers.0.{tail}");
                if i == 0 {
                    // One MLX triple of the same width beside the stored blocks.
                    let (wq, s, b) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
                    map.insert(format!("{base}.weight"), wq);
                    map.insert(format!("{base}.scales"), s);
                    map.insert(format!("{base}.biases"), b);
                } else {
                    map.insert(format!("{base}.weight"), stored(bits));
                }
            }
            assert_eq!(
                validate_packed_tier(&Weights::from_map(map.clone()), "", &cfg, None).unwrap(),
                Some(bits)
            );
            let other = if bits == 4 { 8 } else { 4 };
            let mut mixed = map.clone();
            mixed.insert("layers.0.mlp.down_proj.weight".into(), stored(other));
            assert!(
                validate_packed_tier(&Weights::from_map(mixed.clone()), "", &cfg, None).is_err()
            );
            if bits == 4 {
                // SW-7285 review: the Q8_0 `down_proj` a q4 marker declares as a `--keep-q8`
                // override is the q4 tier; undeclared or miscounted it is refused.
                let declared = |count: usize| {
                    candle_gen::quant::stored_ggml::StoredGgmlWidths::new(
                        4,
                        vec![
                            candle_gen::gen_core::stored_ggml::StoredGgmlOverride::parse(
                                r"mlp\.down_proj$",
                                8,
                                count,
                            )
                            .unwrap(),
                        ],
                    )
                    .unwrap()
                };
                let w = Weights::from_map(mixed);
                assert_eq!(
                    validate_packed_tier(&w, "", &cfg, Some(&declared(1))).unwrap(),
                    Some(4)
                );
                assert!(validate_packed_tier(&w, "", &cfg, Some(&declared(2))).is_err());
                let uniform = candle_gen::quant::stored_ggml::StoredGgmlWidths::uniform(4);
                assert!(validate_packed_tier(&w, "", &cfg, Some(&uniform)).is_err());
            }
            let (_, s, _) = pack_mlx_affine(&dense, bits, MLX_GROUP_SIZE).unwrap();
            map.insert("layers.0.mlp.up_proj.scales".into(), s);
            let error = validate_packed_tier(&Weights::from_map(map), "", &cfg, None)
                .unwrap_err()
                .to_string();
            assert!(error.contains("never both"), "{error}");
        }
    }
}

#[cfg(test)]
mod rope_route_tests {
    use super::*;
    use candle_gen::candle_core::D;
    use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};

    const GEMMA2_ROPE: RopeSpec =
        RopeSpec::split_half(RopeLayout::Bhsd).with_math(RopeMath::Native);

    fn rope_tables(
        head_dim: i32,
        seq: i32,
        theta: f32,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let half = (head_dim / 2) as usize;
        let inv: Vec<f64> = (0..half)
            .map(|i| 1.0 / (theta as f64).powf((2 * i) as f64 / head_dim as f64))
            .collect();
        let hd = head_dim as usize;
        let s = seq as usize;
        let mut cos = vec![0f32; s * hd];
        let mut sin = vec![0f32; s * hd];
        for p in 0..s {
            for j in 0..hd {
                let f = inv[j % half];
                let a = p as f64 * f;
                cos[p * hd + j] = a.cos() as f32;
                sin[p * hd + j] = a.sin() as f32;
            }
        }
        Ok((
            Tensor::from_vec(cos, (s, hd), device)?,
            Tensor::from_vec(sin, (s, hd), device)?,
        ))
    }

    fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        Ok(candle_gen::rope::apply_rope(x, cos, sin, &GEMMA2_ROPE)?)
    }

    /// `rotate_half(x) = cat(-x[..,h:], x[..,:h])` for `[B,H,L,D]` (the former private helper, kept as
    /// the oracle's).
    fn rotate_half(x: &Tensor) -> Result<Tensor> {
        let d = x.dim(D::Minus1)?;
        let x1 = x.narrow(D::Minus1, 0, d / 2)?;
        let x2 = x.narrow(D::Minus1, d / 2, d / 2)?;
        Ok(Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?)
    }

    /// The pre-SW-6129 `apply_rope`, verbatim (the oracle).
    fn former(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let (l, d) = cos.dims2()?;
        let cos = cos.reshape((1, 1, l, d))?;
        let sin = sin.reshape((1, 1, l, d))?;
        let xc = x.broadcast_mul(&cos)?;
        let xs = rotate_half(x)?.broadcast_mul(&sin)?;
        Ok((xc + xs)?)
    }
    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        v.to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// SW-6129: the shared route is bit-identical to the former private chain on CPU over the real
    /// `rope_tables`, f32 / bf16 / f16.
    #[test]
    fn shared_rope_matches_the_former_private_chain() {
        let dev = Device::Cpu;
        let (cos, sin) = rope_tables(256, 23, 10000.0, &dev).unwrap();
        let x32 = Tensor::randn(0f32, 1.0, (2, 4, 23, 256), &dev).unwrap();
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dt).unwrap();
            let (c, sn) = (cos.to_dtype(dt).unwrap(), sin.to_dtype(dt).unwrap());
            let got = apply_rope(&x, &c, &sn).unwrap();
            assert_eq!(bits(&got), bits(&former(&x, &c, &sn).unwrap()), "{dt:?}");
        }
    }

    /// CUDA bf16 smoke: the Gemma-2 RoPE route takes the fused kernel, bit-identical to the shared
    /// reference (switch off) and to the former private chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _rope = ROPE_PATH.guard(Some(true));
        const CALLS: u64 = 1;
        // Gemma-2 2B (Sana's text encoder): 8 heads x 256 over a 300-token prompt.
        let (cos, sin) = rope_tables(256, 300, 10000.0, &dev).unwrap();
        let (cos, sin) = (
            cos.to_dtype(DType::BF16).unwrap(),
            sin.to_dtype(DType::BF16).unwrap(),
        );
        let x = Tensor::randn(0f32, 1.0, (1, 8, 300, 256), &dev).unwrap();
        let x = x.to_dtype(DType::BF16).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = apply_rope(&x, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (CALLS, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = apply_rope(&x, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(bits(&on), bits(&off));
        assert_eq!(bits(&on), bits(&former(&x, &cos, &sin).unwrap()));
    }
}
