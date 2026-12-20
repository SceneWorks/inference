//! Full Z-Image text encoder backed by [`mlx_llm::CausalLm`] + [`mlx_llm::TapPolicy::penultimate`]:
//! token embedding → early-exit Qwen3 decoder stack → the **second-to-last** layer's hidden states
//! (no final norm), in f32. These hidden states are the DiT's `cap_feats` conditioning (after
//! slicing to valid tokens).

use mlx_rs::{Array, Dtype};

use mlx_gen::array::host_i32;
use mlx_gen::nn::TokenEmbedding;
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result, WeightsSource};
use mlx_llm::config::Architecture;
use mlx_llm::core_llm::ComputePrecision;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::primitives::QuantSpec;
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine, TapMaskMode, TapPolicy,
    TapPositions,
};

use super::join;
use super::stream::{
    LayerPricingMeta, ValidatedStreamGuard, ATTENTION_LINEAR_PATHS, MLP_LINEAR_PATHS,
};
#[cfg(test)]
use super::TextRope;

/// Z-Image text-encoder dimensions (Qwen3-style decoder LM).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ZTextEncoderConfig {
    pub vocab_size: i32,
    pub hidden_size: i32,
    pub n_layers: usize,
    pub n_heads: i32,
    pub n_kv_heads: i32,
    pub head_dim: i32,
    pub intermediate_size: i32,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

impl ZTextEncoderConfig {
    /// The production Z-Image-turbo text encoder (`Tongyi-MAI/Z-Image` `text_encoder/`).
    pub fn z_image() -> Self {
        #[cfg(feature = "test-support")]
        {
            let contract = crate::active_encoder_contract();
            if contract != crate::ENCODER_CONTRACT {
                return Self {
                    vocab_size: contract.vocab_size as i32,
                    hidden_size: contract.hidden_size as i32,
                    n_layers: contract.loaded_hidden_layers,
                    n_heads: contract.num_attention_heads as i32,
                    n_kv_heads: contract.num_key_value_heads as i32,
                    head_dim: contract.head_dim as i32,
                    intermediate_size: contract.intermediate_size as i32,
                    rope_theta: contract.rope_theta.get() as f32,
                    rms_norm_eps: contract.rms_norm_eps.get() as f32,
                };
            }
        }
        Self {
            vocab_size: 151936,
            hidden_size: 2560,
            n_layers: 36,
            n_heads: 32,
            n_kv_heads: 8,
            head_dim: 128,
            intermediate_size: 9728,
            rope_theta: 1_000_000.0,
            rms_norm_eps: 1e-6,
        }
    }

    /// Number of decoder layers actually loaded and executed for penultimate (`[-2]`) tapping.
    /// When `n_layers >= 2`, early exit skips the unused final block (`n_layers - 1` executed);
    /// a 1-layer synthetic fixture returns `all_hidden_states[-2] == embed_tokens` (0 layers).
    pub(crate) fn executed_layers(&self) -> usize {
        self.n_layers.saturating_sub(1)
    }
}

pub(crate) const EMBEDDING_PATH: &str = "embed_tokens";

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("z-image text encoder: {other}")),
    }
}

fn z_image_tap_policy(n_layers: usize) -> TapPolicy {
    let base = if n_layers >= 2 {
        TapPolicy::penultimate()
    } else {
        TapPolicy::hidden_states(vec![0])
    };
    base.with_final_norm(FinalNormPolicy::None)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::CausalWithPadding)
}

fn z_image_model_config(cfg: &ZTextEncoderConfig) -> ModelConfig {
    ModelConfig {
        hidden_size: cfg.hidden_size,
        intermediate_size: cfg.intermediate_size,
        num_layers: cfg.n_layers,
        num_heads: cfg.n_heads,
        num_kv_heads: cfg.n_kv_heads,
        head_dim: cfg.head_dim,
        vocab_size: cfg.vocab_size,
        rms_norm_eps: cfg.rms_norm_eps,
        rope_theta: cfg.rope_theta,
        rope_scaling: None,
        tie_word_embeddings: true,
        architecture: Architecture::Qwen3,
        max_position_embeddings: 40_960,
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
        quantization_overrides: Default::default(),
        activation_role: ActivationRole::LlmDecode,
    }
}

/// Returns true iff `key` belongs to the exact Qwen3 subset constructed for `prefix` and
/// `0..loaded_layers` (embed_tokens + loaded layers; excludes unused final layer, norm, lm_head,
/// and spurious bias keys on bias-free Qwen3).
fn is_z_image_encoder_key(prefix: &str, loaded_layers: usize, key: &str) -> bool {
    let rest = if prefix.is_empty() {
        key
    } else {
        let Some(r) = key.strip_prefix(prefix).and_then(|s| s.strip_prefix('.')) else {
            return false;
        };
        r
    };
    if let Some(leaf) = rest.strip_prefix("embed_tokens.") {
        return matches!(leaf, "weight" | "scales" | "biases");
    }
    let Some(after_layers) = rest.strip_prefix("layers.") else {
        return false;
    };
    let Some((idx_str, sub)) = after_layers.split_once('.') else {
        return false;
    };
    let Ok(idx) = idx_str.parse::<usize>() else {
        return false;
    };
    if idx >= loaded_layers {
        return false;
    }
    if matches!(
        sub,
        "input_layernorm.weight"
            | "post_attention_layernorm.weight"
            | "self_attn.q_norm.weight"
            | "self_attn.k_norm.weight"
    ) {
        return true;
    }
    let Some((proj, leaf)) = sub.rsplit_once('.') else {
        return false;
    };
    if !matches!(leaf, "weight" | "scales" | "biases") {
        return false;
    }
    matches!(
        proj,
        "self_attn.q_proj"
            | "self_attn.k_proj"
            | "self_attn.v_proj"
            | "self_attn.o_proj"
            | "mlp.gate_proj"
            | "mlp.up_proj"
            | "mlp.down_proj"
    )
}

/// Lightweight scalar pricing summary of the token embedding table (no retained `Array` handles).
#[derive(Clone, Copy, Debug)]
enum EmbedPricingMeta {
    Native,
    Dense {
        width: u64,
    },
    Quantized {
        codes: u64,
        groups: u64,
        scale_width: u64,
    },
}

impl EmbedPricingMeta {
    fn from_token_embedding(embed: &TokenEmbedding) -> Self {
        match embed {
            TokenEmbedding::Native(..) => Self::Native,
            TokenEmbedding::Dense(w) => Self::Dense {
                width: w.item_size() as u64,
            },
            TokenEmbedding::Quantized { wq, scales, .. } => Self::Quantized {
                codes: wq.shape().last().map_or(0, |&d| d.max(0) as u64),
                groups: scales.shape().last().map_or(0, |&d| d.max(0) as u64),
                scale_width: scales.item_size() as u64,
            },
        }
    }

    fn mark_quantized(&mut self, hidden: i32, bits: i32) {
        if let Self::Dense { width } = *self {
            let h = hidden.max(0) as u64;
            let b = bits.max(1) as u64;
            *self = Self::Quantized {
                codes: (h * b) / 32,
                groups: h / (crate::quant::GROUP_SIZE as u64),
                scale_width: width,
            };
        }
    }

    fn bytes(self, dims: (i32, i32), batch: i32, tokens: i32) -> u64 {
        let (b, s) = (batch.max(0) as u64, tokens.max(0) as u64);
        let hidden = dims.0.max(0) as u64;
        let head_dim = dims.1.max(0) as u64;
        let ab = crate::quantum::ab;
        let rows = match self {
            Self::Native => ab(4, &[b, s]) + ab(12, &[b, s, hidden]),
            Self::Dense { width } => {
                ab(width, &[b, s, hidden]) + if width < 4 { ab(4, &[b, s, hidden]) } else { 0 }
            }
            Self::Quantized {
                codes,
                groups,
                scale_width,
            } => {
                ab(4, &[b, s])
                    + ab(4, &[b, s, codes])
                    + 2 * ab(scale_width, &[b, s, groups])
                    + ab(scale_width, &[b, s, hidden])
                    + ab(4, &[b, s, hidden])
            }
        };
        rows.saturating_add(ab(4, &[s, head_dim / 2]))
            .saturating_add(3 * ab(4, &[1, s, head_dim]))
            .saturating_add(ab(4, &[b, s, s]))
    }
}

pub struct TextEncoder {
    lm: CausalLm,
    cfg: ZTextEncoderConfig,
    prefix: String,
    policy: TapPolicy,
    loaded_layers: usize,
    embed_pricing: EmbedPricingMeta,
    layer_pricing: Option<LayerPricingMeta>,
    /// Present when constructed via [`Self::from_validated_streamable_source`], retaining the
    /// source-integrity guard around [`mlx_llm::CausalLm::from_source_sequential`].
    validated_stream: Option<ValidatedStreamGuard>,
}

impl TextEncoder {
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &ZTextEncoderConfig) -> Result<Self> {
        let policy = z_image_tap_policy(cfg.n_layers);
        let loaded_layers = cfg.executed_layers();
        let model_cfg = z_image_model_config(cfg);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.n_layers)
            .map_err(|e| Error::Msg(format!("z-image text encoder: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32);

        let embed_pricing = {
            let embed = crate::quant::embedding(w, &join(prefix, EMBEDDING_PATH))?;
            EmbedPricingMeta::from_token_embedding(&embed)
        };
        let layer_pricing = if loaded_layers > 0 {
            Some(LayerPricingMeta::from_weights(
                w,
                &join(prefix, "layers.0"),
                cfg,
            )?)
        } else {
            None
        };

        let llm_weights = w
            .select_renamed(|k| {
                is_z_image_encoder_key(prefix, loaded_layers, k).then(|| k.to_string())
            })
            .into_language_weights();
        let lm = CausalLm::build_lazy_with_options(&llm_weights, prefix, model_cfg, None, &options)
            .map_err(from_llm)?;

        Ok(Self {
            lm,
            cfg: *cfg,
            prefix: prefix.to_owned(),
            policy,
            loaded_layers,
            embed_pricing,
            layer_pricing,
            validated_stream: None,
        })
    }

    /// Construct a rung-4 sequential streamed encoder whose source has already passed the
    /// provider's exact architecture contract. Backed by [`mlx_llm::CausalLm::from_source_sequential`]
    /// with the validator retained and rechecked around every windowed pass.
    pub fn from_validated_streamable_source(
        w: &Weights,
        source: mlx_gen::gen_core::ValidatedEncoderSource,
        prefix: &str,
        cfg: &ZTextEncoderConfig,
    ) -> Result<Self> {
        let policy = z_image_tap_policy(cfg.n_layers);
        let loaded_layers = cfg.executed_layers();
        let model_cfg = z_image_model_config(cfg);
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.n_layers)
            .map_err(|e| Error::Msg(format!("z-image text encoder: {e}")))?
            .with_weight_prefix(prefix)
            .with_compute_precision(ComputePrecision::F32);

        let embed_pricing = {
            let embed = crate::quant::embedding(w, &join(prefix, EMBEDDING_PATH))?;
            EmbedPricingMeta::from_token_embedding(&embed)
        };
        let layer_pricing = if loaded_layers > 0 {
            Some(LayerPricingMeta::from_weights(
                w,
                &join(prefix, "layers.0"),
                cfg,
            )?)
        } else {
            None
        };

        let llm_source = source.read_unchanged(|s| match s {
            WeightsSource::Dir(dir) => {
                let mut shards: Vec<std::path::PathBuf> = std::fs::read_dir(dir)?
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
                    .collect();
                shards.sort();
                Ok::<_, Error>(mlx_llm::residency::WeightsSource::validated_dir(
                    dir.clone(),
                    shards,
                ))
            }
            WeightsSource::File(file) => {
                Ok::<_, Error>(mlx_llm::residency::WeightsSource::File(file.clone()))
            }
        })?;
        let lm = CausalLm::from_source_sequential(llm_source, prefix, model_cfg, None, 1, &options)
            .map_err(from_llm)?;

        Ok(Self {
            lm,
            cfg: *cfg,
            prefix: prefix.to_owned(),
            policy,
            loaded_layers,
            embed_pricing,
            layer_pricing,
            validated_stream: Some(ValidatedStreamGuard::new(source, *cfg)),
        })
    }

    /// `true` when this encoder can run the rung-4 text-encoder scope.
    pub fn is_streamable(&self) -> bool {
        self.validated_stream.is_some()
    }

    #[cfg(all(test, target_os = "macos"))]
    pub(crate) fn endpoint_storage_witnesses(&self) -> Vec<&Array> {
        self.lm.layer_input_norm_witnesses()
    }

    /// Quantize the encoder to Q4/Q8 (group_size 64): the token embedding + every layer's Linears
    /// (or recorded for replay on sequential streamed layers). Layer norms stay dense.
    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        let spec = QuantSpec {
            bits,
            group_size: crate::quant::GROUP_SIZE,
            grid: Default::default(),
        };
        self.lm
            .quantize_in_place(spec, true, false)
            .map_err(from_llm)?;
        self.embed_pricing
            .mark_quantized(self.cfg.hidden_size, bits);
        if let Some(meta) = self.layer_pricing.as_mut() {
            meta.mark_quantized();
        }
        if let Some(guard) = self.validated_stream.as_mut() {
            guard.set_quant_bits(bits);
        }
        Ok(())
    }

    /// `input_ids` / `attention_mask`: `[b, s]` int32. Returns `[b, s, hidden]` (f32) — the
    /// second-to-last layer's hidden states, matching the fork's `all_hidden_states[-2]`.
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        if self.validated_stream.is_some() {
            return self.forward_windowed(
                input_ids,
                attention_mask,
                self.loaded_layers.max(1),
                &mlx_gen::CancelFlag::default(),
            );
        }
        self.run_taps(input_ids, attention_mask, None, false)
    }

    /// The token embedding gather, the RoPE tables and the causal/padding mask as one iOS quantum
    /// (priced by [`Self::embed_bytes`]). Returns `(embed, cos, sin, mask)`.
    #[cfg(test)]
    pub(crate) fn embed_quantum(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
    ) -> Result<(Array, Array, Array, Array)> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let quanta = mlx_gen::ios_quantum::enabled();
        if quanta {
            mlx_gen::ios_quantum::before(crate::quantum::TE_EMBED, self.embed_bytes(b, s))?;
        }
        let embed = self.lm.embed(input_ids).map_err(from_llm)?;
        let (cos, sin) = TextRope::new(self.cfg.head_dim, self.cfg.rope_theta).forward(s)?;
        let mask = build_mask(attention_mask, b, s)?;
        if quanta {
            mlx_gen::ios_quantum::finish(crate::quantum::TE_EMBED, &[&embed, &cos, &sin, &mask])?;
        }
        Ok((embed, cos, sin, mask))
    }

    /// [`Self::embed_quantum`]'s counted price at `(batch, tokens)`.
    pub(crate) fn embed_bytes(&self, batch: i32, tokens: i32) -> u64 {
        self.embed_pricing
            .bytes((self.cfg.hidden_size, self.cfg.head_dim), batch, tokens)
    }

    /// The SAME embedding quantum price without constructing a resident layer stack.
    pub(crate) fn embedding_bytes(
        embed_tokens: &TokenEmbedding,
        dims: (i32, i32),
        batch: i32,
        tokens: i32,
    ) -> u64 {
        EmbedPricingMeta::from_token_embedding(embed_tokens).bytes(dims, batch, tokens)
    }

    /// [`forward`](Self::forward) with rung 4's text-encoder scope applied: the layer stack is
    /// materialized `window` layers at a time from the snapshot via
    /// [`mlx_llm::CausalLm::from_source_sequential`].
    pub fn forward_windowed(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        window: usize,
        cancel: &mlx_gen::CancelFlag,
    ) -> Result<Array> {
        let guard = self.validated_stream.as_ref().ok_or_else(|| {
            Error::Msg(
                "z-image: the rung-4 text-encoder scope was requested but this encoder has no \
                 re-openable weights source (an in-memory / ComfyUI load); the contract declares the \
                 text-encoder component unavailable for such a load"
                    .to_owned(),
            )
        })?;
        // Validate window bounds identically to BlockPlan (rejects window == 0).
        let _plan = mlx_gen::block_residency::BlockPlan::new(self.loaded_layers.max(1), window)?;
        guard.ensure_source_unchanged()?;
        self.lm.set_stream_window_size(window);
        let out = self.run_taps(input_ids, attention_mask, Some(cancel), true)?;
        guard.ensure_source_unchanged()?;
        Ok(out)
    }

    fn run_taps(
        &self,
        input_ids: &Array,
        attention_mask: &Array,
        cancel: Option<&mlx_gen::CancelFlag>,
        streamed: bool,
    ) -> Result<Array> {
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let quanta = mlx_gen::ios_quantum::enabled();
        if quanta {
            mlx_gen::ios_quantum::before(crate::quantum::TE_EMBED, self.embed_bytes(b, s))?;
        }
        let embed = self.lm.embed(input_ids).map_err(from_llm)?;
        let mask = build_mask(attention_mask, b, s)?;
        if quanta {
            mlx_gen::ios_quantum::finish(crate::quantum::TE_EMBED, &[&embed, &mask])?;
        }

        let llm_cancel = cancel.map(mlx_gen::CancelFlag::to_llm);
        let run = || {
            self.lm
                .encode_taps_from_embeds(
                    &embed,
                    TapPositions::Contiguous { offset: 0 },
                    AttnMask::Additive(&mask),
                    None,
                    llm_cancel.as_ref(),
                    &self.policy,
                )
                .map_err(from_llm)
        };

        let taps = if quanta {
            let base_scratch = self.layer_pricing.as_ref().map_or(0, |meta| {
                meta.quantum_scratch(b, s, 4, mlx_gen::ios_quantum::Backend::current())
            });
            let per_layer_extras: Vec<u64> = if streamed {
                let guard = self.validated_stream.as_ref();
                (0..self.loaded_layers)
                    .map(|idx| match guard {
                        Some(g) => g.layer_read_bytes(&self.prefix, idx),
                        None => Ok(0),
                    })
                    .collect::<Result<Vec<_>>>()?
            } else {
                Vec::new()
            };
            mlx_llm::layer_gate::with_layer_hooks(
                move |layer_idx| {
                    let extra = per_layer_extras.get(layer_idx).copied().unwrap_or(0);
                    mlx_gen::ios_quantum::before(
                        crate::quantum::TE_LAYER,
                        base_scratch.saturating_add(extra),
                    )
                    .map_err(|e| e.to_string())
                },
                |_layer_idx, hidden| {
                    mlx_gen::ios_quantum::finish(crate::quantum::TE_LAYER, &[hidden])
                        .map_err(|e| e.to_string())
                },
                run,
            )?
        } else {
            run()?
        };

        let out = taps.into_single().map_err(from_llm)?;
        if out.dtype() == Dtype::Float32 {
            Ok(out)
        } else {
            Ok(out.as_dtype(Dtype::Float32)?)
        }
    }
}

/// Carried logical payloads at entry to ONE layer in either production loop. At layer zero,
/// only the incoming embedding is live; later layers carry the running hidden state alongside the
/// RoPE tables and additive mask.
pub(crate) fn layer_carry_bytes(
    index: usize,
    batch: i32,
    tokens: i32,
    hidden: i32,
    head_dim: i32,
) -> u64 {
    let b = crate::quantum::u(batch);
    let s = crate::quantum::u(tokens);
    let ab = crate::quantum::ab;
    (1 + u64::from(index != 0)) * ab(4, &[b, s, crate::quantum::u(hidden)])
        + 2 * ab(4, &[1, s, crate::quantum::u(head_dim)])
        + ab(4, &[b, 1, s, s])
}

/// Additive attention mask `[b, 1, s, s]`: `0` where a query may attend (key is causal **and**
/// not padding), `-inf` otherwise — the fork's causal ⊕ padding combination.
fn build_mask(attention_mask: &Array, b: i32, s: i32) -> Result<Array> {
    let am = host_i32(attention_mask)?;
    let (b, s) = (b as usize, s as usize);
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
    Ok(Array::from_slice(&data, &[b as i32, 1, s as i32, s as i32]))
}

/// The exact projections constructed by the native encoder and covered by its quantize walk.
pub(crate) fn quantization_header_targets(
    prefix: &str,
    cfg: &ZTextEncoderConfig,
) -> Vec<(String, bool)> {
    let mut targets = vec![(join(prefix, EMBEDDING_PATH), true)];
    for layer in 0..cfg.executed_layers() {
        for leaf in ATTENTION_LINEAR_PATHS {
            targets.push((
                join(prefix, &format!("layers.{layer}.self_attn.{leaf}")),
                false,
            ));
        }
        for leaf in MLP_LINEAR_PATHS {
            targets.push((join(prefix, &format!("layers.{layer}.mlp.{leaf}")), false));
        }
    }
    targets
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_carry_deduplicates_only_the_initial_hidden_alias() {
        let ab = crate::quantum::ab;
        let hidden = ab(4, &[1, 5, 64]);
        let tables_and_mask = 2 * ab(4, &[1, 5, 32]) + ab(4, &[1, 1, 5, 5]);
        let entries = (0..3)
            .map(|i| layer_carry_bytes(i, 1, 5, 64, 32))
            .collect::<Vec<_>>();
        assert_eq!(
            entries,
            vec![
                hidden + tables_and_mask,
                2 * hidden + tables_and_mask,
                2 * hidden + tables_and_mask,
            ],
        );
    }

    #[test]
    fn mask_is_causal_and_masks_padding() {
        let am = Array::from_slice(&[1i32, 1, 0], &[1, 3]);
        let m = build_mask(&am, 1, 3).unwrap();
        let v = m.as_slice::<f32>();
        let neg = f32::NEG_INFINITY;
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], neg);
        assert_eq!(v[2], neg);
        assert_eq!(v[3], 0.0);
        assert_eq!(v[4], 0.0);
        assert_eq!(v[5], neg);
        assert_eq!(v[6], 0.0);
        assert_eq!(v[7], 0.0);
        assert_eq!(v[8], neg);
    }

    #[test]
    fn validated_stream_refuses_post_validation_index_redirection_before_load() {
        let root = tempfile::tempdir().unwrap();
        let te = root.path().join("text_encoder");
        let other = root.path().join("other");
        std::fs::create_dir_all(&other).unwrap();
        // Deliberately invalid bytes at the traversal target so any attempt to read it would
        // surface as a safetensors parse error rather than a pre-load index refusal.
        std::fs::write(other.join("model.safetensors"), b"not-a-safetensors-file").unwrap();

        let contract = mlx_gen::gen_core::EncoderContract {
            num_hidden_layers: 2,
            loaded_hidden_layers: 2,
            selected_hidden_layers: &[1],
            ..crate::bounded_encoder_contract()
        };
        gen_core_testkit::write_encoder_contract_fixture(&te, contract).unwrap();
        let source = contract
            .validate_source(&WeightsSource::Dir(te.clone()))
            .unwrap();
        let w = Weights::from_dir(&te).unwrap();
        let cfg = ZTextEncoderConfig {
            vocab_size: contract.vocab_size as i32,
            hidden_size: contract.hidden_size as i32,
            n_layers: contract.num_hidden_layers,
            n_heads: contract.num_attention_heads as i32,
            n_kv_heads: contract.num_key_value_heads as i32,
            head_dim: contract.head_dim as i32,
            intermediate_size: contract.intermediate_size as i32,
            rope_theta: contract.rope_theta.get() as f32,
            rms_norm_eps: contract.rms_norm_eps.get() as f32,
        };

        // After validation seals the direct shard and config, plant a malicious index redirecting
        // a layer outside the validated inventory.
        let index = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model.safetensors",
                "model.layers.0.self_attn.q_proj.weight": "../other/model.safetensors",
            }
        });
        std::fs::write(te.join("model.safetensors.index.json"), index.to_string()).unwrap();

        // The sealed shard + config are untouched, so `ensure_source_unchanged` still passes...
        ValidatedStreamGuard::new(source.clone(), cfg)
            .ensure_source_unchanged()
            .unwrap();

        // ...yet the validated streamed loader MUST refuse the out-of-inventory index target
        // before opening or loading any redirected shard payload.
        let err = match TextEncoder::from_validated_streamable_source(&w, source, "model", &cfg) {
            Ok(_) => panic!("redirected model.safetensors.index.json must be refused"),
            Err(err) => err,
        };
        let msg = err.to_string();
        assert!(
            msg.contains("invalid shard path"),
            "expected pre-load invalid shard path refusal, got: {msg}"
        );
    }
}
