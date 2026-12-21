//! Gemma-2-2B-IT decoder — PiD's and SANA's caption text encoder, backed by
//! [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy`].
//!
//! Port of HF `Gemma2Model` (the `.get_decoder()` stack PiD/SANA loads: embedding → 26
//! norm-sandwich decoder layers → final RMSNorm → last-hidden `[B, L, 2304]`; no `lm_head` /
//! final-logit-softcap needed).
//!
//! Gemma-2 specifics: attention logit soft-capping `50·tanh(s/50)` pre-softmax, no q/k norm,
//! HF rotate-half RoPE, attention scale `query_pre_attn_scalar^-0.5`, GQA (8 query / 4 KV heads,
//! head_dim 256), GeGLU (`gelu-tanh`) MLP, 4-norm sandwich block, `(1 + w)` RMSNorm, and
//! `√hidden_size` embedding scaling — all provided by `mlx_llm::CausalLm` under
//! `Architecture::Gemma2`.

use mlx_rs::ops::{add, multiply};
use mlx_rs::{Array, Dtype};

use mlx_gen::array::scalar;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};
use mlx_llm::config::{Architecture, ModelConfig};
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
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
        other => Error::Msg(format!("gemma2: {other}")),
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

    fn to_llm_config(&self, vocab_size: i32) -> ModelConfig {
        ModelConfig {
            hidden_size: self.hidden_size,
            intermediate_size: self.intermediate_size,
            num_layers: self.num_layers.max(0) as usize,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            head_dim: self.head_dim,
            vocab_size,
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
            uniform_sliding: Some(Box::new(mlx_llm::config::UniformSlidingAttention::gemma2(
                self.num_layers.max(0) as usize,
            ))),
            gemma4: None,
            quantization_overrides: Default::default(),
            activation_role: ActivationRole::LlmDecode,
        }
    }
}

fn dtype_bytes(dtype: Dtype) -> u64 {
    match dtype {
        Dtype::Float16 | Dtype::Bfloat16 => 2,
        _ => 4,
    }
}

/// Sum the promoted dense projection copies a Gemma-2 layer makes when its stored weight dtype
/// differs from the activation `compute` dtype (packed projections run `quantized_matmul` on
/// stored codes and same-dtype dense weights are used in place: 0). Matches
/// `mlx_gen_sana::quantum_pricing::gemma_facts`.
fn layer_promoted_weight_bytes(w: &Weights, layer_prefix: &str, compute: Dtype) -> u64 {
    const PROJECTIONS: [&str; 7] = [
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "mlp.gate_proj",
        "mlp.up_proj",
        "mlp.down_proj",
    ];
    let compute_width = dtype_bytes(compute);
    PROJECTIONS
        .into_iter()
        .filter_map(|suffix| {
            let base = format!("{layer_prefix}.{suffix}");
            if w.get(&format!("{base}.scales")).is_some() {
                return None;
            }
            let weight = w.get(&format!("{base}.weight"))?;
            (weight.dtype() != compute)
                .then(|| weight.size() as u64 * dtype_bytes(weight.dtype()).max(compute_width))
        })
        .fold(0u64, u64::saturating_add)
}

/// Live `[B, L, hidden]` buffers of one RMSNorm, in units of its `element_bytes`-wide input.
fn rms_live(element_bytes: u64) -> u64 {
    if element_bytes >= 4 {
        2
    } else {
        8
    }
}

/// One Gemma-2 decoder layer quantum (norm sandwich → GQA soft-capped attention → norm sandwich →
/// gelu-tanh MLP), priced at activation width `element_bytes` for iOS admission.
pub fn gemma_layer_bytes(
    cfg: &Gemma2Config,
    batch: u64,
    tokens: u64,
    element_bytes: u64,
    weight_bytes: u64,
) -> u64 {
    use mlx_gen::ios_quantum::{attention_block_bytes, AttentionBlockGeometry, Scores};
    attention_block_bytes(AttentionBlockGeometry {
        batch,
        tokens,
        dim: cfg.hidden_size as u64,
        heads: cfg.num_heads as u64,
        context_tokens: 0,
        ff_hidden: cfg.intermediate_size as u64,
        query_rows: tokens,
        element_bytes,
        weight_bytes,
        attn_hidden_live: GEMMA_ATTN_HIDDEN_LIVE + rms_live(element_bytes),
        context_live: 0,
        scores: Scores::Materialized {
            live: 3,
            element_bytes: 4,
        },
        mlp_hidden_live: 2 + rms_live(element_bytes),
        ff_live: GEMMA_FF_LIVE,
    })
}

const GEMMA_ATTN_HIDDEN_LIVE: u64 = 1 + 3 + 4 + 2;
const GEMMA_FF_LIVE: u64 = 5;

/// The embedding/mask quantum for iOS admission.
pub fn gemma_embedding_bytes(
    cfg: &Gemma2Config,
    batch: u64,
    tokens: u64,
    element_bytes: u64,
) -> u64 {
    use mlx_gen::ios_quantum::{elementwise_bytes, tensor_bytes};
    let hidden = cfg.hidden_size as u64;
    let rows = batch.saturating_mul(tokens).saturating_mul(hidden);
    let native_copies = if element_bytes >= 4 { 1 } else { 3 };
    elementwise_bytes(rows, 1)
        .saturating_add(tensor_bytes(element_bytes, &[native_copies, rows]))
        .saturating_add(tensor_bytes(4, &[2, tokens, cfg.head_dim as u64]))
        .saturating_add(tensor_bytes(4, &[batch, tokens, tokens]))
        .saturating_add(tensor_bytes(4, &[batch, tokens]))
}

/// The final-norm quantum for iOS admission.
pub fn gemma_final_norm_bytes(
    cfg: &Gemma2Config,
    batch: u64,
    tokens: u64,
    element_bytes: u64,
) -> u64 {
    use mlx_gen::ios_quantum::tensor_bytes;
    tensor_bytes(
        element_bytes,
        &[
            rms_live(element_bytes),
            batch,
            tokens,
            cfg.hidden_size as u64,
        ],
    )
    .saturating_add(tensor_bytes(4, &[2, batch, tokens]))
}

/// Validate the exact affine or dense embedding layout before constructing any gather graph,
/// returning `(vocab_size, native_dtype)`.
fn validate_embedding_layout(w: &Weights, base: &str, hidden: i32) -> Result<(i32, Dtype)> {
    let weight = w.require(&format!("{base}.weight"))?;
    let scales = w.get(&format!("{base}.scales"));
    let biases = w.get(&format!("{base}.biases"));
    let (valid, dtype) = if let Some(scales) = scales {
        let _bits =
            mlx_gen::quant::packed_bits(weight, scales, mlx_gen::quant::DEFAULT_GROUP_SIZE)?;
        let ok = biases.is_some_and(|biases| {
            biases.shape() == scales.shape() && biases.dtype() == scales.dtype()
        }) && scales.shape()[1] * mlx_gen::quant::DEFAULT_GROUP_SIZE == hidden;
        (ok, scales.dtype())
    } else {
        let ok = biases.is_none()
            && weight.shape().len() == 2
            && weight.shape()[1] == hidden
            && matches!(
                weight.dtype(),
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16
            );
        (ok, weight.dtype())
    };
    if !valid {
        return Err(Error::Msg(format!(
            "Gemma-2: invalid dense/packed embedding layout at {base} (hidden {hidden})"
        )));
    }
    Ok((weight.shape()[0], dtype))
}

/// The Gemma-2 decoder (caption encoder).
pub struct Gemma2 {
    lm: CausalLm,
    cfg: Gemma2Config,
    compute_dtype: Dtype,
    promoted_weight_bytes: Vec<u64>,
    streamed_layer_bytes: Vec<u64>,
}

impl Gemma2 {
    /// `prefix` is `"model."` for the HF checkpoint layout (or `""` for unprefixed test maps).
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Gemma2Config) -> Result<Self> {
        let trimmed = prefix.trim_end_matches('.');
        let (vocab_size, compute_dtype, promoted_weight_bytes) =
            Self::layout_facts(w, trimmed, cfg)?;
        let dot_prefix = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}.")
        };
        let selected = w.select_renamed(|key| {
            if dot_prefix.is_empty() {
                Some(key.to_owned())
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
            compute_dtype,
            compute_dtype,
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self {
            lm,
            cfg: cfg.clone(),
            compute_dtype,
            promoted_weight_bytes,
            streamed_layer_bytes: Vec::new(),
        })
    }

    /// Bound the materialized decoder-window using the shared causal-LM source stack.
    /// Inspect layout from the lazy source handles, then release them before the non-layer load.
    pub fn from_streamed_source(
        weights: Weights,
        path: &std::path::Path,
        prefix: &str,
        cfg: &Gemma2Config,
        window: usize,
    ) -> Result<Self> {
        if window == 0 || window > cfg.num_layers.max(0) as usize {
            return Err(Error::Unsupported(format!(
                "gemma2: invalid transformer window {window} for {} layers",
                cfg.num_layers
            )));
        }
        let trimmed = prefix.trim_end_matches('.');
        let (vocab_size, compute_dtype, promoted_weight_bytes) =
            Self::layout_facts(&weights, trimmed, cfg)?;
        let layer_prefix = if trimmed.is_empty() {
            "layers.".to_owned()
        } else {
            format!("{trimmed}.layers.")
        };
        let mut streamed_layer_bytes = vec![0u64; cfg.num_layers as usize];
        for key in weights.keys() {
            let Some((index, _)) = key
                .strip_prefix(&layer_prefix)
                .and_then(|suffix| suffix.split_once('.'))
            else {
                continue;
            };
            let Some(bytes) = index
                .parse::<usize>()
                .ok()
                .and_then(|i| streamed_layer_bytes.get_mut(i))
            else {
                continue;
            };
            *bytes = bytes.saturating_add(weights.require(key)?.nbytes() as u64);
        }
        drop(weights);
        let options = EncoderLoadOptions::encoder_only().with_weight_prefix(trimmed);
        let lm = CausalLm::from_source_sequential_with_dtypes(
            mlx_llm::residency::WeightsSource::File(path.to_owned()),
            trimmed,
            cfg.to_llm_config(vocab_size),
            None,
            window,
            compute_dtype,
            compute_dtype,
            &options,
        )
        .map_err(from_llm)?;
        Ok(Self {
            lm,
            cfg: cfg.clone(),
            compute_dtype,
            promoted_weight_bytes,
            streamed_layer_bytes,
        })
    }

    fn layout_facts(
        w: &Weights,
        trimmed: &str,
        cfg: &Gemma2Config,
    ) -> Result<(i32, Dtype, Vec<u64>)> {
        let dot_prefix = if trimmed.is_empty() {
            String::new()
        } else {
            format!("{trimmed}.")
        };
        let (vocab_size, compute_dtype) =
            validate_embedding_layout(w, &format!("{dot_prefix}embed_tokens"), cfg.hidden_size)?;
        let promoted_weight_bytes = (0..cfg.num_layers.max(0))
            .map(|i| {
                layer_promoted_weight_bytes(w, &format!("{dot_prefix}layers.{i}"), compute_dtype)
            })
            .collect();
        Ok((vocab_size, compute_dtype, promoted_weight_bytes))
    }

    /// Set a window on the streamed decoder; a resident decoder cannot execute a window.
    pub fn set_stream_window_size(&self, window: usize) -> Result<()> {
        if self.lm.stream_window_size().is_none()
            || window == 0
            || window > self.cfg.num_layers.max(0) as usize
        {
            return Err(Error::Unsupported(format!(
                "gemma2: cannot select transformer window {window} on this encoder"
            )));
        }
        self.lm.set_stream_window_size(window);
        Ok(())
    }

    /// The actual shared loader observation, absent for a resident decoder.
    pub fn stream_observation(&self) -> Option<&mlx_llm::StreamObservation> {
        self.lm
            .stream_observation()
            .map(|observation| observation.as_ref())
    }

    /// The activation dtype of the forward: the stored embedding dtype (dense weight, or the packed
    /// table's scales), which every layer then keeps.
    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    fn layer_quantum_scratches(&self, batch: u64, tokens: u64, element_bytes: u64) -> Vec<u64> {
        let window = self.lm.stream_window_size();
        (0..self.cfg.num_layers.max(0) as usize)
            .map(|i| {
                let streamed_weights = window.map_or(0, |size| {
                    let start = i / size * size;
                    let end = (start + size).min(self.streamed_layer_bytes.len());
                    self.streamed_layer_bytes[start..end]
                        .iter()
                        .copied()
                        .fold(0, u64::saturating_add)
                });
                gemma_layer_bytes(
                    &self.cfg,
                    batch,
                    tokens,
                    element_bytes,
                    self.promoted_weight_bytes.get(i).copied().unwrap_or(0),
                )
                .saturating_add(streamed_weights)
            })
            .collect()
    }

    /// `ids`: `[B, L]` (i32). `pad_mask`: optional `[B, L]` (1 = real, 0 = pad). Returns the
    /// last-hidden states `[B, L, hidden]` in the embedding dtype.
    pub fn forward(&self, ids: &Array, pad_mask: Option<&Array>) -> Result<Array> {
        self.forward_cancelable(ids, pad_mask, None)
    }

    /// The same encoder forward with request cancellation at each shared decoder layer.
    pub fn forward_cancelable(
        &self,
        ids: &Array,
        pad_mask: Option<&Array>,
        cancel: Option<&mlx_gen::CancelFlag>,
    ) -> Result<Array> {
        let llm_cancel = cancel.map(|flag| mlx_llm::CancelFlag::from_arc(flag.as_arc().clone()));
        if cancel.is_some_and(mlx_gen::CancelFlag::is_cancelled) {
            return Err(Error::Canceled);
        }
        let sh = ids.shape();
        let (b, l) = (sh[0], sh[1]);
        let _quantum_scope = mlx_gen::ios_quantum::Scope::new();
        let dtype = self.compute_dtype;
        let element_bytes = dtype_bytes(dtype);
        let (b64, l64) = (b as u64, l as u64);
        // Actual shared Gemma source path (SANA and PiD), not a pricing replay.
        // A fixed scalar tuple neither retains arrays nor evaluates their graph.
        mlx_gen::ios_quantum::diagnostic_metadata(
            "gemma2",
            "native-forward",
            &[
                ("schema", 1),
                ("batch", b64),
                ("tokens", l64),
                ("hidden", self.cfg.hidden_size as u64),
                ("layers", self.cfg.num_layers.max(0) as u64),
                ("heads", self.cfg.num_heads as u64),
                ("kv_heads", self.cfg.num_kv_heads as u64),
                ("head_dim", self.cfg.head_dim as u64),
                ("intermediate", self.cfg.intermediate_size as u64),
                ("dtype", mlx_gen::sampler::sampling_dtype_code(dtype)),
                ("pad_mask", u64::from(pad_mask.is_some())),
            ],
        );

        mlx_gen::ios_quantum::before(
            "Gemma embedding/mask",
            gemma_embedding_bytes(&self.cfg, b64, l64, element_bytes),
        )?;
        let embeds = self.lm.embed(ids).map_err(from_llm)?;
        let mask = match pad_mask {
            None => None,
            Some(pm) => Some(causal_mask(b, l, Some(pm))?.as_dtype(dtype)?),
        };
        match &mask {
            Some(m) => mlx_gen::ios_quantum::finish("Gemma embedding/mask", &[&embeds, m])?,
            None => mlx_gen::ios_quantum::finish("Gemma embedding/mask", &[&embeds])?,
        }

        let x = if self.cfg.num_layers <= 0 {
            embeds
        } else {
            let (attn_mask, mask_mode) = match &mask {
                None => (AttnMask::Causal, TapMaskMode::Causal),
                Some(m) => (AttnMask::Additive(m), TapMaskMode::CausalWithPadding),
            };
            let policy = TapPolicy::final_hidden()
                .with_final_norm(FinalNormPolicy::None)
                .with_combine(TapCombine::Single)
                .with_mask_mode(mask_mode);
            let run_layers = || {
                self.lm.encode_taps_from_embeds(
                    &embeds,
                    TapPositions::Contiguous { offset: 0 },
                    attn_mask,
                    None,
                    llm_cancel.as_ref(),
                    &policy,
                )
            };
            if mlx_gen::ios_quantum::enabled() {
                let scratches = self.layer_quantum_scratches(b64, l64, element_bytes);
                mlx_llm::layer_gate::with_layer_hooks(
                    move |layer| {
                        mlx_gen::ios_quantum::before(
                            "Gemma layer",
                            scratches.get(layer).copied().unwrap_or(u64::MAX),
                        )
                        .map_err(|e| e.to_string())
                    },
                    |_layer, hidden| {
                        mlx_gen::ios_quantum::finish("Gemma layer", &[hidden])
                            .map_err(|e| e.to_string())
                    },
                    run_layers,
                )
            } else {
                run_layers()
            }
            .and_then(|out| out.into_single())
            .map_err(from_llm)?
        };

        mlx_gen::ios_quantum::run(
            "Gemma final norm",
            gemma_final_norm_bytes(&self.cfg, b64, l64, element_bytes),
            || self.lm.apply_final_norm(&x).map_err(from_llm),
        )
    }
}

/// Additive `[B,1,L,L]` causal mask (0 where a query may attend, large-negative otherwise),
/// optionally also masking padding keys (`pad_mask[b,j]==0`).
fn causal_mask(b: i32, l: i32, pad_mask: Option<&Array>) -> Result<Array> {
    let neg = -1e9f32;
    let mut m = vec![0f32; (l * l) as usize];
    for i in 0..l as usize {
        for j in 0..l as usize {
            if j > i {
                m[i * l as usize + j] = neg;
            }
        }
    }
    let causal = Array::from_slice(&m, &[1, 1, l, l]);
    match pad_mask {
        None => Ok(causal),
        Some(pm) => {
            // pad_mask [B,L] (1 real / 0 pad) -> additive key mask [B,1,1,L]
            let pad = pm.as_dtype(Dtype::Float32)?.reshape(&[b, 1, 1, l])?;
            let one = scalar(1.0);
            let key_add = multiply(&mlx_rs::ops::subtract(&one, &pad)?, scalar(neg))?;
            Ok(add(&causal, &key_add)?)
        }
    }
}

#[cfg(test)]
mod embedding_tests {
    use super::*;
    use std::collections::HashMap;

    #[test]
    fn malformed_packed_embeddings_fail_at_load_not_gather() {
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        for bits in [4, 8] {
            let source = Array::from_slice(&[0.25f32; 3 * 128], &[3, 128]);
            let (codes, scales, biases) = mlx_rs::ops::quantize(&source, 64, bits).unwrap();
            let valid = HashMap::from([
                ("e.weight".into(), codes),
                ("e.scales".into(), scales.clone()),
                ("e.biases".into(), biases),
            ]);
            assert!(validate_embedding_layout(&Weights::from_map(valid.clone()), "e", 128).is_ok());
            for missing in ["e.scales", "e.biases", "e.weight"] {
                let mut bad = valid.clone();
                bad.remove(missing);
                assert!(
                    validate_embedding_layout(&Weights::from_map(bad), "e", 128).is_err(),
                    "q{bits}: missing {missing}"
                );
            }
            let mut bad = valid.clone();
            bad.insert("e.biases".into(), Array::from_slice(&[0.0f32; 3], &[3, 1]));
            assert!(validate_embedding_layout(&Weights::from_map(bad), "e", 128).is_err());
            let mut bad = valid.clone();
            bad.insert("e.biases".into(), scales.as_dtype(Dtype::Int32).unwrap());
            assert!(validate_embedding_layout(&Weights::from_map(bad), "e", 128).is_err());
            assert!(validate_embedding_layout(&Weights::from_map(valid), "e", 64).is_err());
        }
    }

    #[test]
    fn promoted_weight_bytes_counts_only_mismatched_dense_projections() {
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        let bf16 = Array::from_slice(&[0.0f32; 8 * 8], &[8, 8])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let f32_same = Array::from_slice(&[0.0f32; 8 * 8], &[8, 8]);
        let packed_src = Array::from_slice(&[0.25f32; 8 * 64], &[8, 64])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let (codes, scales, biases) = mlx_rs::ops::quantize(&packed_src, 64, 4).unwrap();
        let map = HashMap::from([
            (
                "model.layers.0.self_attn.q_proj.weight".into(),
                bf16.clone(),
            ),
            ("model.layers.0.self_attn.k_proj.weight".into(), f32_same),
            ("model.layers.0.self_attn.v_proj.weight".into(), codes),
            ("model.layers.0.self_attn.v_proj.scales".into(), scales),
            ("model.layers.0.self_attn.v_proj.biases".into(), biases),
            ("model.layers.0.mlp.down_proj.weight".into(), bf16),
        ]);
        let w = Weights::from_map(map);
        // Only q_proj (64 elems) and down_proj (64 elems) are dense bf16 against an f32 stream:
        // 2 * 64 * 4 = 512 bytes. k_proj matches f32 (0) and v_proj is packed (0).
        assert_eq!(
            layer_promoted_weight_bytes(&w, "model.layers.0", Dtype::Float32),
            512
        );
        // Against a bf16 stream, q_proj/down_proj match bf16 (0), while k_proj is f32 (64 * 4 = 256).
        assert_eq!(
            layer_promoted_weight_bytes(&w, "model.layers.0", Dtype::Bfloat16),
            256
        );
    }

    #[test]
    fn gemma_quantum_boundaries_refuse_zero_headroom_before_construction() {
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        let cfg = Gemma2Config {
            hidden_size: 32,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            head_dim: 8,
            intermediate_size: 64,
            rope_theta: 10000.0,
            attn_softcap: 50.0,
            query_pre_attn_scalar: 8.0,
            rms_eps: 1e-6,
        };
        for (label, scratch) in [
            ("Gemma embedding/mask", gemma_embedding_bytes(&cfg, 1, 6, 4)),
            ("Gemma layer", gemma_layer_bytes(&cfg, 1, 6, 4, 0)),
            ("Gemma final norm", gemma_final_norm_bytes(&cfg, 1, 6, 4)),
        ] {
            let err = mlx_gen::ios_quantum::with_cpu_diagnostic_headroom(0, || {
                mlx_gen::ios_quantum::before(label, scratch)
            })
            .unwrap_err();
            let msg = err.to_string();
            assert!(
                msg.contains(label) && msg.contains("before construction"),
                "expected refusal naming `{label}` before construction, got: {msg}"
            );
        }
    }

    // No real weights and no GPU: isolate the embedding + Gemma normalization from attention.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn packed_embedding_matches_dequantized_rows_in_native_dtype() {
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        for prefix in ["", "model."] {
            for dtype in [Dtype::Float32, Dtype::Float16, Dtype::Bfloat16] {
                for bits in [4, 8] {
                    let source = Array::from_slice(
                        &(0..7 * 128)
                            .map(|i| (i as f32 * 0.13).sin())
                            .collect::<Vec<_>>(),
                        &[7, 128],
                    )
                    .as_dtype(dtype)
                    .unwrap();
                    let (codes, scales, biases) = mlx_rs::ops::quantize(&source, 64, bits).unwrap();
                    let dense =
                        mlx_rs::ops::dequantize(&codes, &scales, &biases, 64, bits).unwrap();
                    let cfg = Gemma2Config {
                        hidden_size: 128,
                        num_layers: 0,
                        ..Gemma2Config::gemma_2_2b()
                    };
                    let norm = Array::from_slice(&[0.0f32; 128], &[128])
                        .as_dtype(dtype)
                        .unwrap();
                    let mut packed = HashMap::from([
                        (format!("{prefix}embed_tokens.weight"), codes),
                        (format!("{prefix}embed_tokens.scales"), scales),
                        (format!("{prefix}embed_tokens.biases"), biases),
                        (format!("{prefix}norm.weight"), norm.clone()),
                    ]);
                    let model =
                        Gemma2::from_weights(&Weights::from_map(packed.clone()), prefix, &cfg)
                            .unwrap();
                    packed.remove(&format!("{prefix}embed_tokens.scales"));
                    packed.remove(&format!("{prefix}embed_tokens.biases"));
                    packed.insert(format!("{prefix}embed_tokens.weight"), dense);
                    let reference =
                        Gemma2::from_weights(&Weights::from_map(packed), prefix, &cfg).unwrap();
                    // Repeated and out-of-order IDs across batches catch row/gather mistakes.
                    let ids = Array::from_slice(&[6i32, 0, 2, 2, 5, 1], &[2, 3]);
                    let got = model.forward(&ids, None).unwrap();
                    let expected = reference.forward(&ids, None).unwrap();
                    assert_eq!(got.shape(), &[2, 3, 128]);
                    assert_eq!(got.dtype(), dtype);
                    let delta = mlx_rs::ops::subtract(&got, &expected)
                        .unwrap()
                        .abs()
                        .unwrap()
                        .max(None)
                        .unwrap()
                        .item::<f32>();
                    assert!(delta < 1e-6, "q{bits} {dtype:?} {prefix:?}: {delta}");
                }
            }
        }
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED gemma2::embedding_tests::packed_embedding_matches_dequantized_rows_in_native_dtype");
    }
}

#[cfg(all(test, target_os = "macos"))]
#[path = "../../mlx-gen-iris/tests/common/metal_guard.rs"]
mod quantum_metal_guard;

/// Measured-peak proofs of the counted Gemma quanta on the MLX CPU device, Metal trapped, in a
/// child process. Real `CausalLm`-backed Gemma-2 modules at small shapes where activations
/// dominate.
#[cfg(all(test, target_os = "macos"))]
mod quantum_proofs {
    use super::*;
    use mlx_gen::ios_quantum::{assert_tracks_measured, measured_peak_bytes};
    use std::collections::HashMap;

    const MAX_RATIO: f64 = 1.5;

    fn rand(shape: &[i32], seed: u64, dtype: Dtype) -> Array {
        mlx_rs::random::normal::<f32>(shape, None, None, Some(&mlx_rs::random::key(seed).unwrap()))
            .unwrap()
            .multiply(scalar(0.05))
            .unwrap()
            .as_dtype(dtype)
            .unwrap()
    }

    fn model(cfg: &Gemma2Config, vocab: i32, dtype: Dtype) -> Gemma2 {
        let (h, q, kv, i) = (
            cfg.hidden_size,
            cfg.num_heads * cfg.head_dim,
            cfg.num_kv_heads * cfg.head_dim,
            cfg.intermediate_size,
        );
        let mut m = HashMap::new();
        let mut seed = 500;
        let mut put = |m: &mut HashMap<String, Array>, k: String, shape: &[i32]| {
            seed += 1;
            m.insert(k, rand(shape, seed, dtype));
        };
        put(&mut m, "embed_tokens.weight".into(), &[vocab, h]);
        put(&mut m, "norm.weight".into(), &[h]);
        for l in 0..cfg.num_layers {
            let p = format!("layers.{l}");
            for n in [
                "input_layernorm",
                "post_attention_layernorm",
                "pre_feedforward_layernorm",
                "post_feedforward_layernorm",
            ] {
                put(&mut m, format!("{p}.{n}.weight"), &[h]);
            }
            put(&mut m, format!("{p}.self_attn.q_proj.weight"), &[q, h]);
            put(&mut m, format!("{p}.self_attn.k_proj.weight"), &[kv, h]);
            put(&mut m, format!("{p}.self_attn.v_proj.weight"), &[kv, h]);
            put(&mut m, format!("{p}.self_attn.o_proj.weight"), &[h, q]);
            put(&mut m, format!("{p}.mlp.gate_proj.weight"), &[i, h]);
            put(&mut m, format!("{p}.mlp.up_proj.weight"), &[i, h]);
            put(&mut m, format!("{p}.mlp.down_proj.weight"), &[h, i]);
        }
        let arrays: Vec<&Array> = m.values().collect();
        mlx_rs::transforms::eval(arrays).unwrap();
        Gemma2::from_weights(&Weights::from_map(m), "", cfg).unwrap()
    }

    fn cfg(hidden: i32, heads: i32, kv: i32, hd: i32, inter: i32) -> Gemma2Config {
        Gemma2Config {
            hidden_size: hidden,
            num_layers: 1,
            num_heads: heads,
            num_kv_heads: kv,
            head_dim: hd,
            intermediate_size: inter,
            query_pre_attn_scalar: hd as f32,
            ..Gemma2Config::gemma_2_2b()
        }
    }

    #[test]
    #[ignore = "expensive stalled fixture capture; run through the selected iOS capture workflow"]
    fn gemma_quanta_track_their_measured_peaks() {
        const CHILD: &str = "GEMMA_QUANTUM_PROOF_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gemma2::quantum_proofs::gemma_quanta_track_their_measured_peaks",
                    "--include-ignored",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env(CHILD, "1")
                .env("IOS_CAPTURE_IN_CHILD", "1")
                .status()
                .unwrap();
            assert!(status.success());
            println!("\nMODEL_INFERENCE_PARENT_COMPLETED gemma2::quantum_proofs::gemma_quanta_track_their_measured_peaks");
            return;
        }
        mlx_rs::Device::set_default(&mlx_rs::Device::cpu());
        assert!(quantum_metal_guard::forbid_metal());
        assert!(quantum_metal_guard::metal_forbidden());
        let cases = [
            ("attention-dominated", cfg(128, 4, 2, 32, 256), 256),
            ("mlp-dominated", cfg(128, 4, 2, 32, 4096), 64),
            ("norm-scale", cfg(512, 4, 2, 128, 512), 512),
        ];
        for dtype in [Dtype::Float32, Dtype::Bfloat16] {
            for (name, cfg, tokens) in &cases {
                let model = model(cfg, 97, dtype);
                let ids = Array::from_slice(
                    &(0..*tokens).map(|t| t % 97).collect::<Vec<i32>>(),
                    &[1, *tokens],
                );
                let pad = Array::from_slice(
                    &(0..*tokens)
                        .map(|t| if t < tokens - 3 { 1.0 } else { 0.0 })
                        .collect::<Vec<f32>>(),
                    &[1, *tokens],
                );
                ids.eval().unwrap();
                pad.eval().unwrap();
                let eb = dtype_bytes(dtype);
                let t = *tokens as u64;
                let measured =
                    measured_peak_bytes(|| Ok(vec![model.forward(&ids, Some(&pad))?])).unwrap();
                let formula = gemma_embedding_bytes(cfg, 1, t, eb)
                    .max(gemma_layer_bytes(cfg, 1, t, eb, 0))
                    .max(gemma_final_norm_bytes(cfg, 1, t, eb));
                println!(
                    "[gemma forward {name} {dtype:?}] formula {formula} measured {measured} ratio {:.3}",
                    formula as f64 / measured as f64
                );
                assert_tracks_measured("gemma forward", formula, measured, MAX_RATIO);
            }
        }
        if std::env::var_os("IOS_CAPTURE_IN_CHILD").is_some() {
            eprintln!("\nIOS_CAPTURE_BODY_COMPLETED gemma2::quantum_proofs::gemma_quanta_track_their_measured_peaks");
        }

        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED gemma2::quantum_proofs::gemma_quanta_track_their_measured_peaks");
    }
}
