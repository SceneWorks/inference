//! Anima's source text encoder — **Qwen3-0.6B base** (`Qwen3Model`), backed by the shared
//! [`mlx_llm::CausalLm`] decoder and [`mlx_llm::TapPolicy::final_hidden`]. Unlike z-image (which
//! returns the second-to-last layer un-normed for its DiT `cap_feats`), Anima consumes the model's
//! **`last_hidden_state`** — the last layer output AFTER the final `norm` — matching
//! `Qwen3Model(...).last_hidden_state`. The hidden states are then mask-multiplied and fed to the
//! `AnimaTextConditioner` as `source_hidden_states`.

use mlx_rs::{Array, Dtype};

use mlx_gen::nn::build_mask;
use mlx_gen::weights::{join, Weights};
use mlx_gen::{Error, Result};
use mlx_llm::config::Architecture;
use mlx_llm::primitives::activation::ActivationRole;
use mlx_llm::primitives::attention::AttnMask;
use mlx_llm::{
    CausalLm, EncoderLoadOptions, FinalNormPolicy, ModelConfig, TapCombine, TapMaskMode, TapPolicy,
    TapPositions,
};

use crate::config::Qwen3Config;

/// iOS execution-quantum labels (see [`mlx_gen::ios_quantum`]).
pub(crate) const TE_EMBED_QUANTUM: &str = "Anima Qwen3 embed";
pub(crate) const TE_LAYER_QUANTUM: &str = "Anima Qwen3 layer";
pub(crate) const TE_NORM_QUANTUM: &str = "Anima Qwen3 final norm";

/// The activation width a Qwen3 layer quantum runs at: the f32 RoPE tables promote the rotated q/k
/// and everything after them to f32, whatever the incoming hidden state's width.
#[allow(dead_code)]
pub(crate) fn layer_element_bytes(hidden: &Array, rope_table: &Array) -> u64 {
    hidden.item_size().max(rope_table.item_size()) as u64
}

fn from_llm(e: mlx_llm::Error) -> Error {
    match e {
        mlx_llm::Error::Unsupported(m) => Error::Unsupported(m),
        mlx_llm::Error::MissingTensor(k) => Error::MissingTensor(k),
        mlx_llm::Error::Canceled => Error::Canceled,
        other => Error::Msg(format!("anima text encoder: {other}")),
    }
}

fn anima_tap_policy() -> TapPolicy {
    TapPolicy::new(mlx_llm::TapLayers::Final)
        .with_final_norm(FinalNormPolicy::ApplyToFinalBlock)
        .with_combine(TapCombine::Single)
        .with_mask_mode(TapMaskMode::CausalWithPadding)
}

/// The Qwen3-0.6B text tower (token embed → 28 pre-norm decoder layers → final RMSNorm), backed by
/// [`mlx_llm::CausalLm`].
pub struct AnimaQwen3 {
    lm: CausalLm,
    /// The tower's compute dtype. `Bfloat16` for the shipped path (Anima's on-disk Qwen3 weights are
    /// bf16, so this matches the reference `text_encoder.dtype`). `Float32` builds the fp32-TE
    /// **reference** variant that isolates the bf16-conditioning parity offset (sc-10577).
    compute_dtype: Dtype,
    /// Stored weight width in bytes for iOS quantum scratch pricing.
    weight_bytes_per_elem: u64,
    /// Whether the loaded projections are packed/quantized (no dense weight promotion copies).
    projections_quantized: bool,
}

impl AnimaQwen3 {
    /// `prefix` is the checkpoint root of the Qwen3 model (`"model"` for `model.embed_tokens.*`). The
    /// tower runs in **bf16** — matching the shipped path (Anima's Qwen3 weights are bf16 on
    /// disk). Use [`from_weights_dtype`](Self::from_weights_dtype) for the sc-10577 fp32 reference.
    pub fn from_weights(w: &Weights, prefix: &str, cfg: &Qwen3Config) -> Result<Self> {
        Self::from_weights_dtype(w, prefix, cfg, Dtype::Bfloat16)
    }

    /// Build the tower recording an explicit **compute dtype** (sc-10577). `Bfloat16` reproduces the
    /// shipped bf16 path. `Float32` runs the whole tower in fp32 to build the fp32-TE reference
    /// variant that isolates the bf16-conditioning parity offset — preserving fp32 weights when the
    /// caller supplies fp32-upcast weights (`crate::loader::load_conditioning_at_dtype`), or keeping
    /// bf16 weights with per-matmul upcast when bf16 weights are supplied.
    pub fn from_weights_dtype(
        w: &Weights,
        prefix: &str,
        cfg: &Qwen3Config,
        compute_dtype: Dtype,
    ) -> Result<Self> {
        let gate_key = join(prefix, "layers.0.mlp.gate_proj.weight");
        let intermediate_size = if cfg.n_layers > 0 {
            w.require(&gate_key)?.shape()[0]
        } else {
            cfg.hidden_size * 3
        };
        let q_key = join(prefix, "layers.0.self_attn.q_proj.weight");
        let q_scales_key = join(prefix, "layers.0.self_attn.q_proj.scales");
        let projections_quantized = cfg.n_layers > 0 && w.keys().any(|k| k == q_scales_key);
        let weight_dtype = if compute_dtype == Dtype::Float32 && !projections_quantized {
            let probe = if cfg.n_layers > 0 {
                w.require(&q_key)?.dtype()
            } else {
                w.require(&join(prefix, "embed_tokens.weight"))?.dtype()
            };
            match probe {
                Dtype::Float32 | Dtype::Float16 | Dtype::Bfloat16 => probe,
                _ => Dtype::Bfloat16,
            }
        } else {
            compute_dtype
        };
        let weight_bytes_per_elem = crate::transformer::dtype_bytes(weight_dtype);

        let model_cfg = ModelConfig {
            hidden_size: cfg.hidden_size,
            intermediate_size,
            num_layers: cfg.n_layers,
            num_heads: cfg.n_heads,
            num_kv_heads: cfg.n_kv_heads,
            head_dim: cfg.head_dim,
            vocab_size: cfg.vocab_size,
            rms_norm_eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            rope_scaling: None,
            tie_word_embeddings: false,
            architecture: Architecture::Qwen3,
            max_position_embeddings: 0,
            quantization: None,
            moe: None,
            attn_logit_softcap: None,
            final_logit_softcap: None,
            query_pre_attn_scalar: None,
            partial_rotary_factor: 1.0,
            mla: None,
            yarn: None,
            mrope_section: None,
            gemma4: None,
            activation_role: ActivationRole::LlmDecode,
        };
        let policy = anima_tap_policy();
        let options = EncoderLoadOptions::for_tap_policy(&policy, cfg.n_layers)
            .map_err(|e| Error::Msg(format!("anima text encoder: {e}")))?
            .with_weight_prefix(prefix);

        let prefix_dot = if prefix.is_empty() {
            String::new()
        } else {
            format!("{prefix}.")
        };
        let llm_weights = w
            .select_renamed(|k| {
                if prefix_dot.is_empty() || k.starts_with(&prefix_dot) {
                    Some(k.to_string())
                } else {
                    None
                }
            })
            .into_language_weights();
        // Build lazily so header-only iOS pricing over placeholder shapes never forces GPU views;
        // production loaders (`loader::load_text_phase`, `loader::load_conditioning_at_dtype`)
        // materialize accessed tensors right after construction.
        let lm = CausalLm::build_lazy_with_dtypes(
            &llm_weights,
            prefix,
            model_cfg,
            None,
            weight_dtype,
            compute_dtype,
            &options,
        )
        .map_err(from_llm)?;

        Ok(Self {
            lm,
            compute_dtype,
            weight_bytes_per_elem,
            projections_quantized,
        })
    }

    /// Counted iOS quantum scratch for one decoder layer at `(batch, tokens, element_bytes)`.
    pub(crate) fn layer_scratch(
        &self,
        batch: i32,
        tokens: i32,
        element_bytes: u64,
        backend: crate::transformer::Backend,
    ) -> u64 {
        let cfg = self.lm.config();
        let hidden = cfg.hidden_size.max(1) as u64;
        let head_dim = cfg.head_dim.max(1) as u64;
        let q_width = (cfg.num_heads.max(0) as u64) * head_dim;
        let kv_width = (cfg.num_kv_heads.max(0) as u64) * head_dim;
        let intermediate = cfg.intermediate_size.max(0) as u64;
        let units = |width: u64| width.div_ceil(hidden);
        let dense_elements: u64 = if self.projections_quantized {
            0
        } else {
            // q, k, v, o + gate, up, down
            q_width * hidden
                + 2 * kv_width * hidden
                + hidden * q_width
                + 2 * intermediate * hidden
                + hidden * intermediate
        };
        let n = tokens.max(0) as u64;
        let geometry = mlx_gen::ios_quantum::AttentionBlockGeometry {
            batch: batch.max(0) as u64,
            tokens: n,
            dim: hidden,
            heads: q_width / head_dim,
            context_tokens: 0,
            ff_hidden: intermediate,
            query_rows: n,
            element_bytes,
            weight_bytes: if self.weight_bytes_per_elem < element_bytes {
                dense_elements.saturating_mul(element_bytes)
            } else {
                0
            },
            attn_hidden_live: 10
                + 8 * units(q_width)
                + 5 * units(kv_width)
                + 3 * units(intermediate),
            context_live: 0,
            scores: mlx_gen::ios_quantum::sdpa_scores(
                backend,
                head_dim,
                element_bytes,
                &[(n, n, n)],
            ),
            mlp_hidden_live: 0,
            ff_live: 0,
        };
        mlx_gen::ios_quantum::attention_block_bytes(geometry)
    }

    /// The number of decoder layers.
    pub(crate) fn num_layers(&self) -> usize {
        self.lm.loaded_layers()
    }

    /// The tower's compute dtype (`Bfloat16` shipped; `Float32` for the sc-10577 fp32-TE reference).
    pub fn compute_dtype(&self) -> Dtype {
        self.compute_dtype
    }

    /// The embed quantum's counted body: the gathered rows, cast, RoPE tables, and `[B, 1, S, S]`
    /// additive mask.
    pub(crate) fn embed_body_bytes(&self, batch: i32, tokens: i32) -> u64 {
        let (b, s) = (batch.max(0) as u64, tokens.max(0) as u64);
        let eb = crate::transformer::dtype_bytes(self.compute_dtype);
        let hidden = self.lm.config().hidden_size.max(0) as u64;
        let head_dim = self.lm.config().head_dim.max(0) as u64;
        let tb = mlx_gen::ios_quantum::tensor_bytes;
        let cast = if eb < 4 { tb(eb, &[b, s, hidden]) } else { 0 };
        (2 * tb(4, &[b, s, hidden]))
            .saturating_add(cast)
            .saturating_add(mlx_gen::ios_quantum::rope_table_bytes(s, head_dim))
            .saturating_add(tb(4, &[b, s, s]))
            .saturating_add(tb(eb, &[b, s, s]))
    }

    /// The final-norm quantum over the last layer's output.
    pub(crate) fn norm_bytes(&self, batch: i32, tokens: i32, element_bytes: u64) -> u64 {
        3 * mlx_gen::ios_quantum::tensor_bytes(
            element_bytes,
            &[
                batch.max(0) as u64,
                tokens.max(0) as u64,
                self.lm.config().hidden_size.max(0) as u64,
            ],
        )
    }

    /// `input_ids` / `attention_mask`: `[B, S]` int32. Returns the **last_hidden_state**
    /// `[B, S, hidden]` in [`compute_dtype`](Self::compute_dtype) — the last decoder layer AFTER
    /// the final norm (a causal LM with padding masking).
    pub fn forward(&self, input_ids: &Array, attention_mask: &Array) -> Result<Array> {
        let sh = input_ids.shape();
        let (b, s) = (sh[0], sh[1]);
        let _quantum_scope = mlx_gen::ios_quantum::Scope::try_new()?;
        let policy = anima_tap_policy().with_final_norm(FinalNormPolicy::None);

        mlx_gen::ios_quantum::before(TE_EMBED_QUANTUM, self.embed_body_bytes(b, s))?;
        let embeds = self.lm.embed(input_ids).map_err(from_llm)?;
        let mask = build_mask(attention_mask, b, s)?.as_dtype(self.compute_dtype)?;
        mlx_gen::ios_quantum::finish(TE_EMBED_QUANTUM, &[&embeds, &mask])?;

        let eb = crate::transformer::dtype_bytes(self.compute_dtype).max(4);
        let layer_scratch = self.layer_scratch(b, s, eb, crate::transformer::Backend::current());
        let out = if mlx_gen::ios_quantum::enabled() {
            mlx_llm::layer_gate::with_layer_hooks(
                move |_layer| {
                    mlx_gen::ios_quantum::before(TE_LAYER_QUANTUM, layer_scratch)
                        .map_err(|e| e.to_string())
                },
                |_layer, hidden| {
                    mlx_gen::ios_quantum::finish(TE_LAYER_QUANTUM, &[hidden])
                        .map_err(|e| e.to_string())
                },
                || {
                    self.lm.encode_taps_from_embeds(
                        &embeds,
                        TapPositions::Contiguous { offset: 0 },
                        AttnMask::Additive(&mask),
                        None,
                        None,
                        &policy,
                    )
                },
            )
        } else {
            self.lm.encode_taps_from_embeds(
                &embeds,
                TapPositions::Contiguous { offset: 0 },
                AttnMask::Additive(&mask),
                None,
                None,
                &policy,
            )
        }
        .map_err(from_llm)?
        .into_single()
        .map_err(from_llm)?;

        mlx_gen::ios_quantum::run(
            TE_NORM_QUANTUM,
            self.norm_bytes(b, s, out.item_size() as u64),
            || self.lm.apply_final_norm(&out).map_err(from_llm),
        )
    }
}
