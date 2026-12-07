//! Native Qwen2.5-VL-7B planner **LLM backbone** — a stateless feature extractor (candle sibling of
//! `mlx-gen-bernini/src/qwen2_5_vl.rs`, sc-5132), backed by [`candle_llm::CausalLm`] +
//! [`candle_llm::TapPolicy`].
//!
//! Port of the text decoder of the Bernini planner's `Qwen2_5_VLModel` (architecturally stock HF
//! Qwen2.5-VL). The planner runs this as a single forward over `inputs_embeds` and taps
//! `hidden_states[-2]` (the penultimate residual stream — the input to the final decoder layer,
//! pre-final-norm). There is **no** token generation, KV-cache, or `lm_head`.
//!
//! Deltas vs a stock Qwen2 decoder: attention `q/k/v_proj` carry a **bias** while `o_proj` does not,
//! there is **no q/k-norm**, and the rotary is the **3D chunked multimodal RoPE**
//! (`TapPositions::MropeChunked`) driven by externally supplied `(3, L)` position ids + an
//! externally supplied additive 4D attention mask (the planner's flex mask — text/in-vit causal,
//! gen-target bidirectional — via `TapMaskMode::Explicit` + `AttnMask::Additive`).

use std::collections::HashMap;

use candle_gen::candle_core::{DType, Device, Tensor};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::{CandleError, Result as CResult};
use candle_llm::config::{Architecture, ModelConfig};
use candle_llm::primitives::attention::AttnMask;
use candle_llm::primitives::weights::Weights as LlmWeights;
use candle_llm::primitives::Rope;
use candle_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, TapCombine, TapMaskMode, TapPolicy, TapPositions,
};

fn from_llm(e: candle_llm::Error) -> CandleError {
    match e {
        candle_llm::Error::Candle(c) => CandleError::Candle(c),
        candle_llm::Error::Unsupported(m) => CandleError::Unsupported(m),
        candle_llm::Error::Canceled => CandleError::Canceled,
        other => CandleError::Msg(format!("bernini qwen2.5-vl: {other}")),
    }
}

/// Text-decoder config for the Qwen2.5-VL-7B planner backbone (the LLM half of `mllm/config.json`).
#[derive(Clone, Debug)]
pub struct QwenVlTextConfig {
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub intermediate_size: usize,
    pub rms_norm_eps: f64,
    pub rope_theta: f64,
    /// The 3 MRoPE channel sections (temporal, height, width); sum·2 = head_dim.
    pub mrope_section: [usize; 3],
}

impl Default for QwenVlTextConfig {
    /// Qwen2.5-VL-7B-Instruct (the Bernini planner base).
    fn default() -> Self {
        Self {
            hidden_size: 3584,
            num_layers: 28,
            num_heads: 28,
            num_kv_heads: 4,
            head_dim: 128,
            intermediate_size: 18944,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            mrope_section: [16, 24, 24],
        }
    }
}

impl QwenVlTextConfig {
    /// Read from a `qwen2_5_vl_config.json` (the snapshot copy of `mllm/config.json`). The text fields
    /// live at the top level; `head_dim = hidden_size / num_attention_heads`.
    pub fn from_config_json(path: &std::path::Path) -> CResult<Self> {
        let v: serde_json::Value = serde_json::from_slice(
            &std::fs::read(path).map_err(|e| CandleError::Msg(format!("read config: {e}")))?,
        )
        .map_err(|e| CandleError::Msg(format!("parse {}: {e}", path.display())))?;
        let i =
            |k: &str, d: u64| v.get(k).and_then(serde_json::Value::as_u64).unwrap_or(d) as usize;
        let f = |k: &str, d: f64| v.get(k).and_then(serde_json::Value::as_f64).unwrap_or(d);
        let hidden_size = i("hidden_size", 3584);
        let num_heads = i("num_attention_heads", 28);
        let mrope = v
            .get("rope_scaling")
            .and_then(|r| r.get("mrope_section"))
            .and_then(serde_json::Value::as_array)
            .map(|a| {
                let g = |idx: usize, d: usize| {
                    a.get(idx)
                        .and_then(serde_json::Value::as_u64)
                        .map(|x| x as usize)
                        .unwrap_or(d)
                };
                [g(0, 16), g(1, 24), g(2, 24)]
            })
            .unwrap_or([16, 24, 24]);
        Ok(Self {
            hidden_size,
            num_layers: i("num_hidden_layers", 28),
            num_heads,
            num_kv_heads: i("num_key_value_heads", 4),
            head_dim: hidden_size / num_heads,
            intermediate_size: i("intermediate_size", 18944),
            rms_norm_eps: f("rms_norm_eps", 1e-6),
            rope_theta: f("rope_theta", 1_000_000.0),
            mrope_section: mrope,
        })
    }

    fn to_llm_config(&self, vocab_size: usize) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size as i32,
            intermediate_size: self.intermediate_size as i32,
            num_layers: self.num_layers,
            num_heads: self.num_heads as i32,
            num_kv_heads: self.num_kv_heads as i32,
            head_dim: self.head_dim as i32,
            vocab_size: vocab_size as i32,
            rms_norm_eps: self.rms_norm_eps as f32,
            rope_theta: self.rope_theta as f32,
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
            mrope_section: Some([
                self.mrope_section[0] as i32,
                self.mrope_section[1] as i32,
                self.mrope_section[2] as i32,
            ]),
            gemma4: None,
            stored_overrides: Default::default(),
        }
    }
}

/// Insert one projection (`{base}.weight`, optional `.bias`, or packed MLX `.scales`/`.biases` or
/// stored GGML block tensor) from `vb` into `map`, preserving host staging for packed codecs.
fn insert_proj(
    map: &mut HashMap<String, Tensor>,
    native: &mut HashMap<
        String,
        std::sync::Arc<dyn candle_gen::candle_nn::linear::NativeLinearWeight>,
    >,
    vb: &VarBuilder,
    base: &str,
    with_bias: bool,
    dtype: DType,
) -> CResult<()> {
    let wkey = format!("{base}.weight");
    let scales_key = format!("{base}.scales");
    if let Some(op) = vb.native_linear_weight(&wkey)? {
        native.insert(wkey, op);
    } else if vb.contains_tensor(&scales_key) {
        let host_vb = vb.clone().set_device(Device::Cpu);
        map.insert(
            wkey,
            host_vb.get_unchecked_dtype(&format!("{base}.weight"), DType::U32)?,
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
        map.insert(
            wkey,
            host_vb.get_unchecked_dtype(&format!("{base}.weight"), DType::U8)?,
        );
    } else {
        map.insert(
            wkey,
            vb.get_unchecked_dtype(&format!("{base}.weight"), dtype)?,
        );
    }
    if with_bias {
        let bkey = format!("{base}.bias");
        map.insert(bkey.clone(), vb.get_unchecked_dtype(&bkey, dtype)?);
    }
    Ok(())
}

/// Extract `[3, L]` MRoPE position rows as three host `Vec<i32>` slices.
fn extract_mrope_rows(position_ids: &Tensor) -> CResult<[Vec<i32>; 3]> {
    let (rows, l) = position_ids.dims2()?;
    if rows != 3 {
        return Err(CandleError::Msg(format!(
            "qwen2_5_vl: position_ids must be [3, L], got [{rows}, {l}]"
        )));
    }
    let flat: Vec<i64> = position_ids
        .to_device(&Device::Cpu)?
        .to_dtype(DType::I64)?
        .flatten_all()?
        .to_vec1::<i64>()?;
    let to_i32 = |slice: &[i64]| slice.iter().map(|&v| v as i32).collect::<Vec<i32>>();
    Ok([
        to_i32(&flat[0..l]),
        to_i32(&flat[l..2 * l]),
        to_i32(&flat[2 * l..3 * l]),
    ])
}

/// The native Qwen2.5-VL-7B text decoder, run as a stateless penultimate-hidden-state extractor.
pub struct Qwen25VlText {
    lm: CausalLm,
    cfg: QwenVlTextConfig,
    device: Device,
}

impl Qwen25VlText {
    /// Build from a `VarBuilder` **already rooted at the model namespace** (`model.*` for the snapshot
    /// layout, `w.model.*` for the golden fixture). Reads `embed_tokens.weight`, `layers.{i}.*`,
    /// `norm.weight`.
    pub fn new(cfg: QwenVlTextConfig, vb: VarBuilder) -> CResult<Self> {
        let device = vb.device().clone();
        let dtype = vb.dtype();
        let mut map = HashMap::with_capacity(cfg.num_layers * 16 + 2);
        let mut native = HashMap::new();
        let embed = vb.get_unchecked_dtype("embed_tokens.weight", dtype)?;
        let vocab_size = embed.dim(0)?;
        map.insert("embed_tokens.weight".into(), embed);
        map.insert(
            "norm.weight".into(),
            vb.get_unchecked_dtype("norm.weight", dtype)?,
        );

        for i in 0..cfg.num_layers {
            let p = format!("layers.{i}");
            map.insert(
                format!("{p}.input_layernorm.weight"),
                vb.get_unchecked_dtype(&format!("{p}.input_layernorm.weight"), dtype)?,
            );
            map.insert(
                format!("{p}.post_attention_layernorm.weight"),
                vb.get_unchecked_dtype(&format!("{p}.post_attention_layernorm.weight"), dtype)?,
            );
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.self_attn.q_proj"),
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.self_attn.k_proj"),
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.self_attn.v_proj"),
                true,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.self_attn.o_proj"),
                false,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.mlp.gate_proj"),
                false,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.mlp.up_proj"),
                false,
                dtype,
            )?;
            insert_proj(
                &mut map,
                &mut native,
                &vb,
                &format!("{p}.mlp.down_proj"),
                false,
                dtype,
            )?;
        }

        let llm_w = LlmWeights::from_map_with_native(map, native, device.clone());
        let options = EncoderLoadOptions::encoder_only()
            .with_weight_prefix("")
            .with_prefer_dequant_forward(true);
        let lm = CausalLm::from_weights_on_device_with_options(
            &llm_w,
            "",
            cfg.to_llm_config(vocab_size),
            None,
            dtype,
            &device,
            &options,
        )
        .map_err(from_llm)?;

        Ok(Self { lm, cfg, device })
    }

    pub fn config(&self) -> &QwenVlTextConfig {
        &self.cfg
    }

    /// The device the backbone weights live on. Planner-side host tensors (token ids, MRoPE position
    /// ids, the additive attention mask) must be moved onto this device before the forward, otherwise
    /// `embed_tokens.index_select`, `mrope_cos_sin`, and `scores.broadcast_add(mask)` hard-error with
    /// `DeviceMismatchBinaryOp` on CUDA (sc-11148 / F-079).
    pub fn device(&self) -> &Device {
        &self.device
    }

    /// Token embedding: `input_ids` `[B,L]` (int) → `[B,L,hidden]` (the reference's
    /// `get_input_embeddings()`).
    pub fn embed(&self, input_ids: &Tensor) -> CResult<Tensor> {
        let ids = input_ids.to_dtype(DType::U32)?.to_device(&self.device)?;
        self.lm.embed(&ids).map_err(from_llm)
    }

    /// Assemble the multimodal rotary `(cos, sin)` for the layer apply, each `[1, L, head_dim]` in
    /// `dtype`. `position_ids` is `[3, L]` int (temporal / height / width rows).
    pub fn mrope_cos_sin(&self, position_ids: &Tensor, dtype: DType) -> CResult<(Tensor, Tensor)> {
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let rope = Rope::standard(self.cfg.head_dim as i32, self.cfg.rope_theta as f32);
        rope.mrope_cos_sin(
            [&t, &h, &w],
            self.cfg.mrope_section,
            dtype,
            position_ids.device(),
        )
        .map_err(from_llm)
    }

    /// Normalize the additive attention `mask` to a 4D `[B?,1,L,L]` tensor on `embeds.device()`
    /// matching `embeds.dtype()`.
    fn prepare_mask(embeds: &Tensor, mask: &Tensor) -> CResult<Tensor> {
        let mask = mask.to_device(embeds.device())?.to_dtype(embeds.dtype())?;
        match mask.rank() {
            3 => Ok(mask.unsqueeze(1)?),
            4 => Ok(mask),
            r => Err(CandleError::Msg(format!(
                "qwen2_5_vl: attention mask must be 3D or 4D, got {r}D"
            ))),
        }
    }

    /// Full stateless forward. `embeds` `[B,L,hidden]`; `position_ids` `[3,L]` int; `mask` an additive
    /// 4D attention mask (`[1,1,L,L]`, `0`/`-inf`).
    ///
    /// Returns **all** hidden states exactly as HF `output_hidden_states=True`: `[embeds, layer0_out,
    /// …, layer_{N-2}_out, final_norm(layer_{N-1}_out)]` — `N+1` entries. The planner's penultimate tap
    /// is [`Self::penultimate`] (`[-2]` = the input to the final decoder layer).
    pub fn forward(
        &self,
        embeds: &Tensor,
        position_ids: &Tensor,
        mask: &Tensor,
    ) -> CResult<Vec<Tensor>> {
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let mask = Self::prepare_mask(embeds, mask)?;
        let policy = TapPolicy::all_hidden_states()
            .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
            .with_combine(TapCombine::List)
            .with_mask_mode(TapMaskMode::Explicit);
        self.lm
            .encode_taps_from_embeds(
                embeds,
                TapPositions::MropeChunked {
                    positions: [&t, &h, &w],
                    sections: Some(self.cfg.mrope_section),
                },
                AttnMask::Additive(&mask),
                None,
                None,
                &policy,
            )
            .and_then(|out| out.into_list())
            .map_err(from_llm)
    }

    /// The planner feature: the penultimate hidden state `hidden_states[-2]` (the residual stream
    /// feeding the final decoder layer, pre-final-norm) — `[B,L,hidden]`.
    pub fn penultimate(
        &self,
        embeds: &Tensor,
        position_ids: &Tensor,
        mask: &Tensor,
    ) -> CResult<Tensor> {
        if self.cfg.num_layers <= 1 {
            return Ok(embeds.clone());
        }
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let mask = Self::prepare_mask(embeds, mask)?;
        let policy = TapPolicy::penultimate()
            .with_final_norm(FinalNormPolicy::None)
            .with_combine(TapCombine::Single)
            .with_mask_mode(TapMaskMode::Explicit);
        self.lm
            .encode_taps_from_embeds(
                embeds,
                TapPositions::MropeChunked {
                    positions: [&t, &h, &w],
                    sections: Some(self.cfg.mrope_section),
                },
                AttnMask::Additive(&mask),
                None,
                None,
                &policy,
            )
            .and_then(|out| out.into_single())
            .map_err(from_llm)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{Device, D};
    use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};
    use candle_gen::testkit::{tensor_cosine, tensor_max_abs_diff};
    use std::collections::HashMap;

    const MROPE: RopeSpec = RopeSpec::split_half(RopeLayout::Bshd).with_math(RopeMath::Native);

    fn apply_mrope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> CResult<Tensor> {
        Ok(candle_gen::rope::apply_rope(x, cos, sin, &MROPE)?)
    }

    /// HF half-split rotary `rotate_half`: `cat(-x[d/2:], x[:d/2])` on the last axis (the former
    /// private helper of `apply_mrope`, kept as the test oracle).
    fn rotate_half(x: &Tensor) -> CResult<Tensor> {
        let d = x.dim(D::Minus1)?;
        let half = d / 2;
        let x1 = x.narrow(D::Minus1, 0, half)?;
        let x2 = x.narrow(D::Minus1, half, d - half)?;
        Ok(Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?)
    }

    /// The pre-SW-6129 `apply_mrope`, verbatim.
    fn former_mrope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
        let cos = cos.unsqueeze(2).unwrap();
        let sin = sin.unsqueeze(2).unwrap();
        (x.broadcast_mul(&cos).unwrap() + rotate_half(x).unwrap().broadcast_mul(&sin).unwrap())
            .unwrap()
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        v.to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    fn mrope_tables(l: usize, hd: usize, dt: DType, dev: &Device) -> (Tensor, Tensor) {
        let a = (Tensor::randn(0f32, 1.0, (1, l, hd / 2), dev).unwrap() * 30.0).unwrap();
        let emb = Tensor::cat(&[&a, &a], 2).unwrap();
        (
            emb.cos().unwrap().to_dtype(dt).unwrap(),
            emb.sin().unwrap().to_dtype(dt).unwrap(),
        )
    }

    /// SW-6129: the shared M-RoPE route is bit-identical to the former private chain on CPU.
    #[test]
    fn mrope_shared_route_matches_former() {
        let dev = Device::Cpu;
        let (l, h, hd) = (11, 4, 128);
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let (cos, sin) = mrope_tables(l, hd, dt, &dev);
            let x = Tensor::randn(0f32, 1.0, (2, l, h, hd), &dev).unwrap();
            let x = x.to_dtype(dt).unwrap();
            let got = apply_mrope(&x, &cos, &sin).unwrap();
            assert_eq!(bits(&got), bits(&former_mrope(&x, &cos, &sin)), "{dt:?}");
        }
    }

    /// CUDA bf16 smoke: the M-RoPE route takes the fused kernel, bit-identical to the shared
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
        // Qwen2.5-VL-7B: 28 q heads x 128 over a 1024-token prompt.
        let (l, h, hd) = (1024, 28, 128);
        let (cos, sin) = mrope_tables(l, hd, DType::BF16, &dev);
        let x = Tensor::randn(0f32, 1.0, (1, l, h, hd), &dev).unwrap();
        let x = x.to_dtype(DType::BF16).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = apply_mrope(&x, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (1, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = apply_mrope(&x, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(bits(&on), bits(&off));
        assert_eq!(bits(&on), bits(&former_mrope(&x, &cos, &sin)));
    }

    /// The default config matches Qwen2.5-VL-7B (head_dim derived = 128, GQA groups = 7).
    #[test]
    fn config_shapes() {
        let c = QwenVlTextConfig::default();
        assert_eq!(c.head_dim, c.hidden_size / c.num_heads);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.num_heads / c.num_kv_heads, 7);
        assert_eq!(c.mrope_section.iter().sum::<usize>() * 2, c.head_dim);
    }

    /// rotate_half is the NeoX half-split: `[a,b,c,d] → [-c,-d,a,b]`.
    #[test]
    fn rotate_half_neox() {
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 1, 1, 4), &Device::Cpu).unwrap();
        let r = rotate_half(&x).unwrap();
        let got: Vec<f32> = r.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(got, vec![-3.0, -4.0, 1.0, 2.0]);
    }

    /// MRoPE channel stitch: for a text segment all three position rows are equal, so the assembled
    /// cos/sin must equal a plain 1D rotary table (the reference note: "the three rotary position index
    /// of text embedding is always the same → no difference with modern LLMs").
    #[test]
    fn mrope_text_equals_1d() {
        let cfg = QwenVlTextConfig {
            num_layers: 0,
            ..QwenVlTextConfig::default()
        };
        let vb = VarBuilder::from_tensors(
            HashMap::from([
                (
                    "embed_tokens.weight".into(),
                    Tensor::zeros((8, cfg.hidden_size), DType::F32, &Device::Cpu).unwrap(),
                ),
                (
                    "norm.weight".into(),
                    Tensor::ones((cfg.hidden_size,), DType::F32, &Device::Cpu).unwrap(),
                ),
            ]),
            DType::F32,
            &Device::Cpu,
        );
        let backbone = Qwen25VlText::new(cfg.clone(), vb).unwrap();
        let l = 5usize;
        let row: Vec<i64> = (0..l as i64).collect();
        let mut data = Vec::new();
        for _ in 0..3 {
            data.extend_from_slice(&row);
        }
        let pos = Tensor::from_vec(data, (3, l), &Device::Cpu).unwrap();
        let (cos, _sin) = backbone.mrope_cos_sin(&pos, DType::F32).unwrap();
        assert_eq!(cos.dims(), &[1, l, cfg.head_dim]);

        // A plain 1D rotary table over the same positions.
        let half = cfg.head_dim / 2;
        let inv: Vec<f32> = (0..half)
            .map(|j| (1.0 / cfg.rope_theta.powf((2 * j) as f64 / cfg.head_dim as f64)) as f32)
            .collect();
        let inv = Tensor::from_vec(inv, (1, half), &Device::Cpu).unwrap();
        let p = Tensor::from_vec(
            row.iter().map(|&x| x as f32).collect::<Vec<_>>(),
            (l, 1),
            &Device::Cpu,
        )
        .unwrap();
        let freqs = p.matmul(&inv).unwrap();
        let emb = Tensor::cat(&[&freqs, &freqs], 1).unwrap();
        let cos1d = emb.cos().unwrap().reshape((1, l, cfg.head_dim)).unwrap();

        let diff = (&cos - &cos1d)
            .unwrap()
            .abs()
            .unwrap()
            .flatten_all()
            .unwrap()
            .max(0)
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 1e-6,
            "text MRoPE must equal 1D rotary, max|Δ|={diff}"
        );
    }

    /// A tiny synthetic backbone (head_dim 8 = 2 heads × 4, 1 kv head, mrope [1,2,1]) with `n` real
    /// decoder layers, runnable on CPU — the residual stack without the 7B weights.
    fn tiny_backbone(n: usize, dev: &Device) -> (Qwen25VlText, QwenVlTextConfig) {
        let cfg = QwenVlTextConfig {
            hidden_size: 16,
            num_layers: n,
            num_heads: 2,
            num_kv_heads: 1,
            head_dim: 8,
            intermediate_size: 32,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            mrope_section: [1, 2, 1],
        };
        let mut m: HashMap<String, Tensor> = HashMap::new();
        let mut put = |k: &str, shape: &[usize]| {
            m.insert(
                k.to_string(),
                Tensor::randn(0f32, 0.2f32, shape, dev).unwrap(),
            );
        };
        let h = cfg.hidden_size;
        let (nh, nkv, hd) = (cfg.num_heads, cfg.num_kv_heads, cfg.head_dim);
        put("embed_tokens.weight", &[8, h]);
        put("norm.weight", &[h]);
        for i in 0..n {
            let b = format!("layers.{i}");
            put(&format!("{b}.input_layernorm.weight"), &[h]);
            put(&format!("{b}.post_attention_layernorm.weight"), &[h]);
            put(&format!("{b}.self_attn.q_proj.weight"), &[nh * hd, h]);
            put(&format!("{b}.self_attn.q_proj.bias"), &[nh * hd]);
            put(&format!("{b}.self_attn.k_proj.weight"), &[nkv * hd, h]);
            put(&format!("{b}.self_attn.k_proj.bias"), &[nkv * hd]);
            put(&format!("{b}.self_attn.v_proj.weight"), &[nkv * hd, h]);
            put(&format!("{b}.self_attn.v_proj.bias"), &[nkv * hd]);
            put(&format!("{b}.self_attn.o_proj.weight"), &[h, nh * hd]);
            put(
                &format!("{b}.mlp.gate_proj.weight"),
                &[cfg.intermediate_size, h],
            );
            put(
                &format!("{b}.mlp.up_proj.weight"),
                &[cfg.intermediate_size, h],
            );
            put(
                &format!("{b}.mlp.down_proj.weight"),
                &[h, cfg.intermediate_size],
            );
        }
        let vb = VarBuilder::from_tensors(m, DType::F32, dev);
        (Qwen25VlText::new(cfg.clone(), vb).unwrap(), cfg)
    }

    /// F-143: the memory-lean [`Qwen25VlText::penultimate`] must return **bit-identical** results to the
    /// full-Vec `forward(...)[len-2]` it replaces — the last decoder layer and the final norm only feed
    /// `[-1]`, so skipping them cannot perturb `[-2]`. Checked across a multi-layer stack and the
    /// empty-stack edge (where `[-2]` is `embeds` itself).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn penultimate_matches_forward() {
        let dev = Device::Cpu;
        let l = 6usize;
        // MRoPE position ids [3, L] (all axes share the text row) + an all-attend additive mask.
        let row: Vec<i64> = (0..l as i64).collect();
        let mut pdata = Vec::new();
        for _ in 0..3 {
            pdata.extend_from_slice(&row);
        }
        let mk_inputs = |cfg: &QwenVlTextConfig| {
            let embeds = Tensor::randn(0f32, 1f32, (1, l, cfg.hidden_size), &dev).unwrap();
            let pos = Tensor::from_vec(pdata.clone(), (3, l), &dev).unwrap();
            let mask = Tensor::zeros((1, 1, l, l), DType::F32, &dev).unwrap();
            (embeds, pos, mask)
        };
        // `hidden_states[-2]` is only defined with ≥2 hidden states, i.e. ≥1 decoder layer.
        for n in [1usize, 2, 3] {
            let (bb, cfg) = tiny_backbone(n, &dev);
            let (embeds, pos, mask) = mk_inputs(&cfg);
            let all = bb.forward(&embeds, &pos, &mask).unwrap();
            assert_eq!(all.len(), n + 1, "forward keeps N+1 hidden states");
            let want = &all[all.len() - 2];
            let got = bb.penultimate(&embeds, &pos, &mask).unwrap();
            assert_eq!(got.dims(), want.dims());
            assert_eq!(
                tensor_max_abs_diff(&got, want),
                0.0,
                "penultimate (n={n}) must equal forward()[-2] bit-for-bit"
            );
        }
        // Degenerate empty stack: `forward` yields a single state, so `[-2]` is undefined; the lean
        // path returns `embeds`.
        let (bb0, cfg0) = tiny_backbone(0, &dev);
        let (embeds, pos, mask) = mk_inputs(&cfg0);
        let got0 = bb0.penultimate(&embeds, &pos, &mask).unwrap();
        assert_eq!(
            tensor_max_abs_diff(&got0, &embeds),
            0.0,
            "empty stack → embeds"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen2_5_vl::tests::penultimate_matches_forward");
    }

    // --- sc-11062: packed-detect planner LLM linears --------------------------------------------

    fn pack_into(
        map: &mut HashMap<String, Tensor>,
        name: &str,
        out_dim: usize,
        in_dim: usize,
        dev: &Device,
    ) -> Tensor {
        let w = Tensor::randn(0f32, 0.1f32, (out_dim, in_dim), dev).unwrap();
        let (wq, scales, biases) =
            candle_gen::quant::pack_mlx_affine(&w, 4, 64).expect("pack q4 group-64");
        let grid = candle_gen::quant::dequant_mlx_q4_reference_gs(&wq, &scales, &biases, 64)
            .expect("dequant grid")
            .to_device(dev)
            .unwrap();
        map.insert(format!("{name}.weight"), wq);
        map.insert(format!("{name}.scales"), scales);
        map.insert(format!("{name}.biases"), biases);
        grid
    }

    /// sc-11062: when the tier ships the MLX-packed triple for the Qwen2.5-VL LLM linears,
    /// [`Qwen25VlText`] loads **packed** via `candle_llm::CausalLm` and its forward reproduces the
    /// affine grid the pack represents; a dense tier (no `.scales`) loads dense.
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn attn_and_mlp_load_packed_when_scales_present() {
        use candle_gen::candle_core::safetensors::MmapedSafetensors;
        let dev = Device::Cpu;
        let cfg = QwenVlTextConfig {
            hidden_size: 64,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            head_dim: 64,
            intermediate_size: 128,
            rms_norm_eps: 1e-6,
            rope_theta: 10000.0,
            mrope_section: [16, 8, 8],
        };
        let (h, qd, kvd, inter) = (
            cfg.hidden_size,
            cfg.num_heads * cfg.head_dim,
            cfg.num_kv_heads * cfg.head_dim,
            cfg.intermediate_size,
        );

        let mut pmap: HashMap<String, Tensor> = HashMap::new();
        let mut dmap: HashMap<String, Tensor> = HashMap::new();
        let embed = Tensor::randn(0f32, 0.1f32, (8, h), &dev).unwrap();
        let norm = Tensor::ones((h,), DType::F32, &dev).unwrap();
        for m in [&mut pmap, &mut dmap] {
            m.insert("embed_tokens.weight".into(), embed.clone());
            m.insert("norm.weight".into(), norm.clone());
            m.insert("layers.0.input_layernorm.weight".into(), norm.clone());
            m.insert(
                "layers.0.post_attention_layernorm.weight".into(),
                norm.clone(),
            );
        }
        let attn = "layers.0.self_attn";
        let mlp = "layers.0.mlp";
        for (name, out_d, in_d) in [
            (format!("{attn}.q_proj"), qd, h),
            (format!("{attn}.k_proj"), kvd, h),
            (format!("{attn}.v_proj"), kvd, h),
            (format!("{attn}.o_proj"), h, qd),
            (format!("{mlp}.gate_proj"), inter, h),
            (format!("{mlp}.up_proj"), inter, h),
            (format!("{mlp}.down_proj"), h, inter),
        ] {
            let grid = pack_into(&mut pmap, &name, out_d, in_d, &dev);
            dmap.insert(format!("{name}.weight"), grid);
        }
        for (proj, out) in [("q_proj", qd), ("k_proj", kvd), ("v_proj", kvd)] {
            let b = Tensor::randn(0f32, 0.1f32, (out,), &dev).unwrap();
            pmap.insert(format!("{attn}.{proj}.bias"), b.clone());
            dmap.insert(format!("{attn}.{proj}.bias"), b);
        }

        let tmp_guard = tempfile::tempdir().unwrap();
        let ptmp = tmp_guard.path().join("sc11062_planner_packed.safetensors");
        let dtmp = tmp_guard.path().join("sc11062_planner_dense.safetensors");
        candle_gen::candle_core::safetensors::save(&pmap, &ptmp).unwrap();
        candle_gen::candle_core::safetensors::save(&dmap, &dtmp).unwrap();
        // SAFETY: freshly written, single-reader for the test.
        let pst = unsafe { MmapedSafetensors::new(&ptmp).unwrap() };
        let dst = unsafe { MmapedSafetensors::new(&dtmp).unwrap() };
        let pvb = VarBuilder::from_backend(Box::new(pst), DType::F32, dev.clone());
        let dvb = VarBuilder::from_backend(Box::new(dst), DType::F32, dev.clone());

        let packed = Qwen25VlText::new(cfg.clone(), pvb).expect("packed backbone");
        let dense = Qwen25VlText::new(cfg.clone(), dvb).expect("dense backbone");
        assert!(
            packed.lm.is_quantized(),
            "packed backbone must load quantized"
        );
        assert!(!dense.lm.is_quantized(), "dense backbone must stay dense");

        let l = 4usize;
        let embeds = Tensor::randn(0f32, 1f32, (1, l, h), &dev).unwrap();
        let row: Vec<i64> = (0..l as i64).collect();
        let pos = Tensor::from_vec([row.clone(), row.clone(), row].concat(), (3, l), &dev).unwrap();
        let mask = Tensor::zeros((1, 1, l, l), DType::F32, &dev).unwrap();
        let got = packed.forward(&embeds, &pos, &mask).unwrap();
        let want = dense.forward(&embeds, &pos, &mask).unwrap();
        let cos = tensor_cosine(got.last().unwrap(), want.last().unwrap()) as f32;
        assert!(cos > 0.9999, "packed vs grid cosine {cos:.6}");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED qwen2_5_vl::tests::attn_and_mlp_load_packed_when_scales_present");
    }
}
