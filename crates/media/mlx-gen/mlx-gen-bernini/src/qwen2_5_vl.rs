//! sc-5132: native Qwen2.5-VL-7B planner **LLM backbone** — a stateless feature extractor, backed
//! by [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`].
//!
//! Port of the text decoder of `_vendor/bernini/bernini/models/modeling_qwen2_5_vl.py`
//! (`Qwen2_5_VLModel`, architecturally stock HF Qwen2.5-VL). The Bernini planner runs this as a
//! single forward pass over `inputs_embeds` and taps `hidden_states[-2]` (the penultimate residual
//! stream — the input to the final decoder layer, pre-final-norm). There is **no** token generation,
//! KV-cache, or `lm_head` here — those are dropped (the `lm_head` tensor is dropped at conversion,
//! sc-5144).
//!
//! Deltas vs the sensenova Qwen3 backbone: **single path** (no dual MoT stacks), attention
//! `q/k/v_proj` carry a **bias** while `o_proj` does not, there is **no q/k-norm**, and the rotary
//! is the **3D chunked multimodal RoPE** (`TapPositions::MropeChunked`) driven by externally
//! supplied `(3, L)` position ids and an externally supplied additive 4D attention mask (the
//! planner's flex mask — text/in-vit causal, gen-target bidirectional — via
//! `TapMaskMode::Explicit` + `AttnMask::Additive`).

use mlx_rs::{Array, Dtype};

use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::{Architecture, ModelConfig};
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::projection::{QuantGrid, QuantSpec};
use mlx_llm::primitives::Rope;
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
        other => Error::Msg(format!("bernini qwen2.5-vl: {other}")),
    }
}

/// Text-decoder config for the Qwen2.5-VL-7B planner backbone (the LLM half of `mllm/config.json`).
#[derive(Clone, Debug)]
pub struct QwenVlTextConfig {
    pub hidden_size: i32,
    pub num_layers: i32,
    pub num_heads: i32,
    pub num_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub rms_norm_eps: f32,
    pub rope_theta: f32,
    /// The 3 MRoPE channel sections (temporal, height, width); sum·2 = head_dim.
    pub mrope_section: [usize; 3],
    /// `Some((bits, group_size))` when the snapshot ships a **pre-quantized** backbone (a hosted quant
    /// tier — sc-9945): `from_weights` then loads the packed `.weight`/`.scales`/`.biases` triples for
    /// the decoder Linears instead of dense weights. Parsed from a `"quantization": {"bits","group_size"}`
    /// block in `qwen2_5_vl_config.json`. `None` for the legacy dense snapshot (quantized at load time).
    pub quantization: Option<(i32, i32)>,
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
            quantization: None,
        }
    }
}

impl QwenVlTextConfig {
    /// Read from a `qwen2_5_vl_config.json` (the sc-5144 snapshot copy of `mllm/config.json`). The
    /// text fields live at the top level; `head_dim = hidden_size / num_attention_heads`.
    pub fn from_config_json(path: &std::path::Path) -> Result<Self> {
        let v: serde_json::Value =
            serde_json::from_slice(&mlx_gen::gen_core::__model_input_reader!(
std::fs::read(path),
"crates/media/mlx-gen/mlx-gen-bernini/src/qwen2_5_vl.rs::from_config_json::std::fs::read@3425",
ArtifactInput,
path,
|__model_input_path| std::fs::read(__model_input_path)
)?)
            .map_err(|e| Error::Msg(format!("parse {}: {e}", path.display())))?;
        let i = |k: &str, d: i64| v.get(k).and_then(serde_json::Value::as_i64).unwrap_or(d) as i32;
        let f = |k: &str, d: f64| v.get(k).and_then(serde_json::Value::as_f64).unwrap_or(d) as f32;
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
            quantization: v.get("quantization").and_then(|q| {
                let bits = q.get("bits").and_then(serde_json::Value::as_i64)? as i32;
                let group = q
                    .get("group_size")
                    .and_then(serde_json::Value::as_i64)
                    .unwrap_or(64) as i32;
                Some((bits, group))
            }),
        })
    }

    fn to_llm_config(&self, vocab_size: i32) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_layers: self.num_layers.max(0) as usize,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size,
            rms_norm_eps: self.rms_norm_eps,
            rope_theta: self.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen25Vl,
            max_position_embeddings: 0,
            quantization: self.quantization.map(|(bits, group_size)| QuantSpec {
                group_size,
                bits,
                grid: QuantGrid::Computed,
            }),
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
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        }
    }
}

/// Extract `[3, L]` MRoPE position rows as three host `Vec<i32>` slices.
fn extract_mrope_rows(position_ids: &Array) -> Result<[Vec<i32>; 3]> {
    let sh = position_ids.shape();
    if sh.len() != 2 || sh[0] != 3 {
        return Err(Error::Msg(format!(
            "qwen2_5_vl: position_ids must be [3, L], got {sh:?}"
        )));
    }
    let l = sh[1] as usize;
    let flat = position_ids.reshape(&[-1])?.as_dtype(Dtype::Int32)?;
    mlx_gen::exec_policy::materialize(&flat)?;
    let data = flat.as_slice::<i32>();
    Ok([
        data[0..l].to_vec(),
        data[l..2 * l].to_vec(),
        data[2 * l..3 * l].to_vec(),
    ])
}

/// The native Qwen2.5-VL-7B text decoder, run as a stateless penultimate-hidden-state extractor.
pub struct Qwen25VlText {
    lm: CausalLm,
    cfg: QwenVlTextConfig,
}

impl Qwen25VlText {
    /// Build from a converted planner snapshot's `qwen2_5_vl.safetensors` (keys `model.*`). `prefix`
    /// is the model namespace — `"model"` for the sc-5144 layout.
    pub fn from_weights(w: &Weights, cfg: QwenVlTextConfig, prefix: &str) -> Result<Self> {
        let trimmed = prefix.trim_end_matches('.');
        let embed_key = if trimmed.is_empty() {
            "embed_tokens.weight".to_string()
        } else {
            format!("{trimmed}.embed_tokens.weight")
        };
        let embed = w.require(&embed_key)?;
        let vocab_size = embed.shape()[0];
        let dtype = embed.dtype();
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
        let options = EncoderLoadOptions::encoder_only().with_weight_prefix(trimmed);
        let lm = CausalLm::from_weights_with_dtypes(
            &llm_w,
            trimmed,
            cfg.to_llm_config(vocab_size),
            None,
            dtype,
            dtype,
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self { lm, cfg })
    }

    pub fn config(&self) -> &QwenVlTextConfig {
        &self.cfg
    }

    /// Quantize every decoder layer's attention projections + SwiGLU linears (Q4/Q8, group 64). The
    /// token embedding and RMSNorms stay dense. (sc-5146 load-time quantization.)
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let spec = QuantSpec {
            group_size: 64,
            bits,
            grid: QuantGrid::Computed,
        };
        self.lm
            .quantize_in_place(spec, false, false)
            .map_err(from_llm)
    }

    /// Token embedding: `input_ids` `[B,L]` int32 → `[B,L,hidden]` (the reference's
    /// `get_input_embeddings()`), preserving the embedding dtype (bf16).
    pub fn embed(&self, input_ids: &Array) -> Result<Array> {
        self.lm.embed(input_ids).map_err(from_llm)
    }

    /// Assemble the multimodal rotary `(cos, sin)` for the layer apply, each `[1, L, head_dim]` in
    /// `dtype`. `position_ids` is `[3, L]` int32 (temporal / height / width rows).
    pub fn mrope_cos_sin(&self, position_ids: &Array, dtype: Dtype) -> Result<(Array, Array)> {
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let rope = Rope::standard(self.cfg.head_dim, self.cfg.rope_theta);
        rope.mrope_cos_sin([&t, &h, &w], self.cfg.mrope_section, dtype)
            .map_err(from_llm)
    }

    /// Full stateless forward. `embeds` `[B,L,hidden]`; `position_ids` `[3,L]` int32; `mask` an
    /// additive 4D attention mask (`[1,1,L,L]` or `[B,1,L,L]`, `0`/`-inf`).
    ///
    /// Returns **all** hidden states exactly as HF `output_hidden_states=True`: `[embeds,
    /// layer0_out, …, layer_{N-2}_out, final_norm(layer_{N-1}_out)]` — `N+1` entries. The planner's
    /// penultimate tap is [`Self::penultimate`] (`[-2]` = the input to the final decoder layer).
    pub fn forward(
        &self,
        embeds: &Array,
        position_ids: &Array,
        mask: &Array,
    ) -> Result<Vec<Array>> {
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let mask = mask.as_dtype(embeds.dtype())?;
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
    pub fn penultimate(&self, embeds: &Array, position_ids: &Array, mask: &Array) -> Result<Array> {
        if self.cfg.num_layers <= 1 {
            return Ok(embeds.clone());
        }
        let [t, h, w] = extract_mrope_rows(position_ids)?;
        let mask = mask.as_dtype(embeds.dtype())?;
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
    use mlx_gen::nn::rotate_half;
    use mlx_rs::ops::{concatenate_axis, multiply};
    use std::collections::HashMap;

    /// MRoPE channel stitch: for a text segment all three position rows are equal, so the assembled
    /// cos/sin must equal a plain 1D rotary table (the reference note: "the three rotary position
    /// index of text embedding is always the same → no difference with modern LLMs"). We check that
    /// property holds, and that the table has the right shape.
    #[test]
    fn mrope_text_equals_1d() {
        let cfg = QwenVlTextConfig {
            num_layers: 0,
            ..QwenVlTextConfig::default()
        };
        let w = Weights::from_map(HashMap::from([
            (
                "embed_tokens.weight".to_string(),
                Array::zeros::<f32>(&[8, cfg.hidden_size]).unwrap(),
            ),
            (
                "norm.weight".to_string(),
                Array::ones::<f32>(&[cfg.hidden_size]).unwrap(),
            ),
        ]));
        let backbone = Qwen25VlText::from_weights(&w, cfg.clone(), "").unwrap();
        let l = 5;
        // All three axes share the same positions [0..5) → a pure-text segment.
        let row: Vec<i32> = (0..l).collect();
        let mut data = Vec::new();
        for _ in 0..3 {
            data.extend_from_slice(&row);
        }
        let pos = Array::from_slice(&data, &[3, l]);
        let (cos, sin) = backbone.mrope_cos_sin(&pos, Dtype::Float32).unwrap();
        assert_eq!(cos.shape(), &[1, l, cfg.head_dim]);

        // A plain 1D rotary table over the same positions.
        let half = (cfg.head_dim / 2) as usize;
        let inv: Vec<f32> = (0..half)
            .map(|j| 1.0f32 / cfg.rope_theta.powf((2 * j) as f32 / cfg.head_dim as f32))
            .collect();
        let inv = Array::from_slice(&inv, &[1, half as i32]);
        let p = Array::from_slice(&row.iter().map(|&x| x as f32).collect::<Vec<_>>(), &[l, 1]);
        let freqs = multiply(&p, &inv).unwrap();
        let emb = concatenate_axis(&[&freqs, &freqs], -1).unwrap();
        let cos1d = emb.cos().unwrap().expand_dims(0).unwrap();

        let diff = mlx_rs::ops::subtract(&cos, &cos1d)
            .unwrap()
            .abs()
            .unwrap()
            .max(None)
            .unwrap()
            .item::<f32>();
        assert!(
            diff < 1e-6,
            "text MRoPE must equal 1D rotary, max|Δ|={diff}"
        );
        let _ = sin;
    }

    /// rotate_half is the NeoX half-split: `[a,b,c,d] → [-c,-d,a,b]`.
    #[test]
    fn rotate_half_neox() {
        let x = Array::from_slice(&[1.0f32, 2.0, 3.0, 4.0], &[1, 1, 1, 4]);
        let r = rotate_half(&x).unwrap();
        let got: Vec<f32> = r.flatten(None, None).unwrap().as_slice::<f32>().to_vec();
        assert_eq!(got, vec![-3.0, -4.0, 1.0, 2.0]);
    }

    /// The default config matches Qwen2.5-VL-7B (head_dim derived = 128, GQA groups = 7).
    #[test]
    fn config_shapes() {
        let c = QwenVlTextConfig::default();
        assert_eq!(c.head_dim, c.hidden_size / c.num_heads);
        assert_eq!(c.head_dim, 128);
        assert_eq!(c.num_heads / c.num_kv_heads, 7);
        assert_eq!(
            c.mrope_section.iter().sum::<usize>() * 2,
            c.head_dim as usize
        );
    }
}
