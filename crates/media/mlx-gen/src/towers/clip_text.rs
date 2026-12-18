//! Shared MLX CLIP text encoder tower (`SW-7004`).
//!
//! Unifies CLIP-L (SDXL TE1, FLUX, SD3, CLIP), OpenCLIP-bigG (SDXL TE2, SD3), and CLIP-H (SAM3)
//! behind one parameterized implementation:
//! - Config presets: [`ClipTextConfig::clip_l_77`], [`ClipTextConfig::clip_l_77_projected`],
//!   [`ClipTextConfig::openclip_bigg_77`], [`ClipTextConfig::sam3_clip_h_32`].
//! - Activations: [`ClipActivation::QuickGelu`] vs [`ClipActivation::GeluExact`].
//! - Attention masks: [`ClipMaskMode::CausalImplicit`], [`ClipMaskMode::CausalAdditive`],
//!   [`ClipMaskMode::CausalPadding`].
//! - Head projection: [`ClipHeadConfig::None`], [`ClipHeadConfig::EosProjected`],
//!   [`ClipHeadConfig::PerTokenProjected`].
//! - EOS pooling strategy: [`EosPoolStrategy::FirstArgmax`] vs [`EosPoolStrategy::Argmax`].
//! - Optional iOS quantum observation hooks ([`ClipQuantumHooks`]) so SDXL's iOS pricing/guards
//!   compose without duplicating the tower.

use mlx_rs::fast::layer_norm;
use mlx_rs::ops::add;
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::array::host_i32;
use crate::attention::{AttentionOp, AttnMask, AttnPolicy};
use crate::exec_policy::MlxExecPolicy;
use crate::nn::{gelu_exact, gelu_quick, TokenEmbedding};
use crate::quant::DEFAULT_GROUP_SIZE;
use crate::towers::t5::quantize_token_embedding;
use crate::weights::{join, Weights};
use crate::{Error, Result};
use gen_core::exec_policy::ExecPolicy as _;

/// CLIP MLP activation function.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipActivation {
    /// OpenAI CLIP-L `x * sigmoid(1.702 * x)` (dtype-preserving).
    QuickGelu,
    /// OpenCLIP bigG / SAM3 CLIP-H exact erf-GELU.
    GeluExact,
}

/// CLIP self-attention causal / padding mask mode.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ClipMaskMode {
    /// Implicit causal SDPA (`AttnMask::Causal`, no materialized mask tensor; FLUX).
    CausalImplicit,
    /// Materialized additive causal mask (`-6e4` for fp16, `-1e9` for f32; SDXL / SD3 / CLIP).
    CausalAdditive,
    /// Materialized additive causal + key-padding mask (`-1e9` on future or padded keys; SAM3).
    CausalPadding,
}

/// Strategy for locating the EOS token index in a token-id row when pooling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EosPoolStrategy {
    /// First maximal token id (`np.argmax` / `mx.argmax` tie-breaking; required when `pad == eos`).
    FirstArgmax,
    /// Last maximal token id (`Iterator::max_by_key` semantics).
    Argmax,
}

/// Output projection head configuration attached to the CLIP text tower.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ClipHeadConfig {
    /// No `text_projection` head (SDXL TE1, FLUX CLIP-L).
    None,
    /// Bias-free (or configurable-bias) `text_projection` applied to the pooled EOS vector
    /// (SDXL TE2, SD3 CLIP-L/bigG, CLIP text embedder).
    EosProjected { prefix: String, bias: bool },
    /// Per-token `text_projection` applied to every position of `last_hidden_state`
    /// (SAM3 1024→256 `detector_model.text_projection`).
    PerTokenProjected { prefix: String, bias: Option<bool> },
}

/// Configuration for the shared MLX CLIP text tower.
#[derive(Clone, Debug, PartialEq)]
pub struct ClipTextConfig {
    pub num_layers: usize,
    pub model_dims: i32,
    pub num_heads: i32,
    pub max_length: i32,
    pub vocab_size: i32,
    pub projection_dim: Option<i32>,
    pub activation: ClipActivation,
    pub layer_norm_eps: f32,
    pub mask_mode: ClipMaskMode,
    pub eos_pool: EosPoolStrategy,
    pub head: ClipHeadConfig,
}

impl ClipTextConfig {
    /// CLIP-L / ViT-L (`openai/clip-vit-large-patch14`), 77 tokens, no projection head.
    pub fn clip_l_77() -> Self {
        Self {
            num_layers: 12,
            model_dims: 768,
            num_heads: 12,
            max_length: 77,
            vocab_size: 49408,
            projection_dim: None,
            activation: ClipActivation::QuickGelu,
            layer_norm_eps: 1e-5,
            mask_mode: ClipMaskMode::CausalAdditive,
            eos_pool: EosPoolStrategy::FirstArgmax,
            head: ClipHeadConfig::None,
        }
    }

    /// FLUX.1 CLIP-L (implicit causal mask, no projection head).
    pub fn flux_clip_l_77() -> Self {
        Self {
            mask_mode: ClipMaskMode::CausalImplicit,
            ..Self::clip_l_77()
        }
    }

    /// CLIP-L with 768→768 EOS `text_projection` (SD3 CLIP-L, CLIP text embedder).
    pub fn clip_l_77_projected() -> Self {
        Self {
            projection_dim: Some(768),
            head: ClipHeadConfig::EosProjected {
                prefix: "text_projection".to_owned(),
                bias: false,
            },
            ..Self::clip_l_77()
        }
    }

    /// OpenCLIP-bigG (`text_encoder_2` for SDXL and SD3), 77 tokens, 1280→1280 EOS projection.
    pub fn openclip_bigg_77() -> Self {
        Self {
            num_layers: 32,
            model_dims: 1280,
            num_heads: 20,
            max_length: 77,
            vocab_size: 49408,
            projection_dim: Some(1280),
            activation: ClipActivation::GeluExact,
            layer_norm_eps: 1e-5,
            mask_mode: ClipMaskMode::CausalAdditive,
            eos_pool: EosPoolStrategy::FirstArgmax,
            head: ClipHeadConfig::EosProjected {
                prefix: "text_projection".to_owned(),
                bias: false,
            },
        }
    }

    /// SAM3 CLIP-H text tower (24 layers, 1024 dims, 16 heads, 32 tokens, exact GELU,
    /// causal + key-padding mask, per-token 1024→256 `text_projection`).
    pub fn sam3_clip_h_32(proj_prefix: impl Into<String>) -> Self {
        Self {
            num_layers: 24,
            model_dims: 1024,
            num_heads: 16,
            max_length: 32,
            vocab_size: 49408,
            projection_dim: Some(256),
            activation: ClipActivation::GeluExact,
            layer_norm_eps: 1e-5,
            mask_mode: ClipMaskMode::CausalPadding,
            eos_pool: EosPoolStrategy::FirstArgmax,
            head: ClipHeadConfig::PerTokenProjected {
                prefix: proj_prefix.into(),
                bias: None,
            },
        }
    }
}

/// Optional iOS quantum pricing / guarding hooks invoked during [`ClipTextTower::forward_with_hooks`].
pub trait ClipQuantumHooks {
    fn open_scope(&self) -> Result<Option<crate::ios_quantum::Scope>> {
        Ok(None)
    }
    fn embeddings_quantum(
        &self,
        _b: i32,
        _n: i32,
        _dim: i32,
        _tok_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        None
    }
    fn layer_quantum(
        &self,
        _layer_idx: usize,
        _layer: &ClipTextLayer,
        _b: i32,
        _n: i32,
        _x_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        None
    }
    fn final_quantum(
        &self,
        _tower: &ClipTextTower,
        _b: i32,
        _n: i32,
        _x_dtype: Dtype,
    ) -> Option<(&'static str, u64)> {
        None
    }
    fn split_layer_attn_mlp(&self) -> bool {
        false
    }
}

/// Default no-op quantum observer (zero overhead off iOS / non-SDXL callers).
pub struct NoopClipQuantum;
impl ClipQuantumHooks for NoopClipQuantum {}

/// Outputs returned by [`ClipTextTower::forward`].
pub struct ClipTextOutput {
    /// Final-layer-norm'd sequence `[B, N, D]`.
    pub last_hidden_state: Array,
    /// Per-encoder-layer hidden states before `final_layer_norm` (length = `num_layers`).
    pub hidden_states: Vec<Array>,
    /// EOS-token pooled output `[B, proj_or_D]` (projected when `ClipHeadConfig::EosProjected`).
    pub pooled: Array,
    /// Per-token projected output `[B, N, proj_dim]` when `ClipHeadConfig::PerTokenProjected`.
    pub projected_tokens: Option<Array>,
}

/// One CLIP text encoder layer: pre-norm self-attention + pre-norm MLP, both residual.
pub struct ClipTextLayer {
    ln1_w: Array,
    ln1_b: Array,
    ln2_w: Array,
    ln2_b: Array,
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    out: AdaptableLinear,
    fc1: AdaptableLinear,
    fc2: AdaptableLinear,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
    act: ClipActivation,
}

impl ClipTextLayer {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &ClipTextConfig,
        lin: &impl Fn(&Weights, &str, bool) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let g = |name: &str| w.require(&join(prefix, name)).cloned();
        let head_dim = cfg.model_dims / cfg.num_heads;
        Ok(Self {
            ln1_w: g("layer_norm1.weight")?,
            ln1_b: g("layer_norm1.bias")?,
            ln2_w: g("layer_norm2.weight")?,
            ln2_b: g("layer_norm2.bias")?,
            q: lin(w, &join(prefix, "self_attn.q_proj"), true)?,
            k: lin(w, &join(prefix, "self_attn.k_proj"), true)?,
            v: lin(w, &join(prefix, "self_attn.v_proj"), true)?,
            out: lin(w, &join(prefix, "self_attn.out_proj"), true)?,
            fc1: lin(w, &join(prefix, "mlp.fc1"), true)?,
            fc2: lin(w, &join(prefix, "mlp.fc2"), true)?,
            num_heads: cfg.num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            eps: cfg.layer_norm_eps,
            act: cfg.activation,
        })
    }

    pub fn ln1_w(&self) -> &Array {
        &self.ln1_w
    }
    pub fn ln1_b(&self) -> &Array {
        &self.ln1_b
    }
    pub fn ln2_w(&self) -> &Array {
        &self.ln2_w
    }
    pub fn ln2_b(&self) -> &Array {
        &self.ln2_b
    }
    pub fn q(&self) -> &AdaptableLinear {
        &self.q
    }
    pub fn k(&self) -> &AdaptableLinear {
        &self.k
    }
    pub fn v(&self) -> &AdaptableLinear {
        &self.v
    }
    pub fn out(&self) -> &AdaptableLinear {
        &self.out
    }
    pub fn fc1(&self) -> &AdaptableLinear {
        &self.fc1
    }
    pub fn fc2(&self) -> &AdaptableLinear {
        &self.fc2
    }
    pub fn num_heads(&self) -> i32 {
        self.num_heads
    }
    pub fn head_dim(&self) -> i32 {
        self.head_dim
    }

    pub fn materialize_weights(&self) -> Result<()> {
        MlxExecPolicy::new().materialize_all([
            &self.ln1_w,
            &self.ln1_b,
            &self.ln2_w,
            &self.ln2_b,
        ])?;
        for linear in [&self.q, &self.k, &self.v, &self.out, &self.fc1, &self.fc2] {
            linear.materialize_weights()?;
        }
        Ok(())
    }

    /// Run this encoder layer over `x` `[B, N, D]` with explicit `mask` and optional iOS
    /// attention/MLP split materialization.
    pub fn forward_with_mask(
        &self,
        x: &Array,
        mask: AttnMask<'_>,
        split_attn_mlp: bool,
    ) -> Result<Array> {
        let y = layer_norm(x, Some(&self.ln1_w), Some(&self.ln1_b), self.eps)?;
        let y = self.attention(&y, mask)?;
        let x = add(x, &y)?;
        if split_attn_mlp {
            MlxExecPolicy::new().materialize(&x)?;
        }
        let y = layer_norm(&x, Some(&self.ln2_w), Some(&self.ln2_b), self.eps)?;
        let y = self.fc1.forward(&y)?;
        let y = match self.act {
            ClipActivation::QuickGelu => gelu_quick(&y)?,
            ClipActivation::GeluExact => gelu_exact(&y)?,
        };
        let y = self.fc2.forward(&y)?;
        Ok(add(&x, &y)?)
    }

    fn attention(&self, x: &Array, mask: AttnMask<'_>) -> Result<Array> {
        let sh = x.shape();
        let (b, n) = (sh[0], sh[1]);
        let to_heads = |a: Array| -> Result<Array> {
            Ok(a.reshape(&[b, n, self.num_heads, self.head_dim])?
                .transpose_axes(&[0, 2, 1, 3])?)
        };
        let q = to_heads(self.q.forward(x)?)?;
        let k = to_heads(self.k.forward(x)?)?;
        let v = to_heads(self.v.forward(x)?)?;
        let o = AttentionOp::attend_bhsd(&q, &k, &v, self.scale, mask, AttnPolicy::dense())?;
        let o =
            o.transpose_axes(&[0, 2, 1, 3])?
                .reshape(&[b, n, self.num_heads * self.head_dim])?;
        self.out.forward(&o)
    }

    fn projections_mut(&mut self) -> [&mut AdaptableLinear; 6] {
        [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.out,
            &mut self.fc1,
            &mut self.fc2,
        ]
    }
}

/// Shared MLX CLIP text encoder tower.
pub struct ClipTextTower {
    token_embedding: TokenEmbedding,
    position_embedding: TokenEmbedding,
    layers: Vec<ClipTextLayer>,
    final_ln_w: Array,
    final_ln_b: Array,
    text_projection: Option<AdaptableLinear>,
    cfg: ClipTextConfig,
}

impl ClipTextTower {
    /// Load from `w` rooted at `clip_prefix` (e.g. `"text_model"` or
    /// `"detector_model.text_encoder.text_model"`). Projection keys are taken from `cfg.head`.
    pub fn from_weights(
        w: &Weights,
        clip_prefix: &str,
        cfg: &ClipTextConfig,
        group_size: i32,
    ) -> Result<Self> {
        Self::from_weights_with_linear_loader(
            w,
            clip_prefix,
            cfg,
            group_size,
            |weights, base, bias| crate::quant::lin(weights, base, bias, group_size),
        )
    }

    /// Load using a caller-provided linear loader callback (e.g. SDXL's `crate::quant::lin` or
    /// SAM3's bias-auto-detecting `load_linear`).
    pub fn from_weights_with_linear_loader(
        w: &Weights,
        clip_prefix: &str,
        cfg: &ClipTextConfig,
        group_size: i32,
        lin: impl Fn(&Weights, &str, bool) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let token_embedding = crate::quant::embedding(
            w,
            &join(clip_prefix, "embeddings.token_embedding"),
            group_size,
        )?;
        let position_embedding = crate::quant::embedding(
            w,
            &join(clip_prefix, "embeddings.position_embedding"),
            group_size,
        )?;
        let layers = (0..cfg.num_layers)
            .map(|i| {
                ClipTextLayer::from_weights(
                    w,
                    &join(clip_prefix, &format!("encoder.layers.{i}")),
                    cfg,
                    &lin,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let final_ln_w = w
            .require(&join(clip_prefix, "final_layer_norm.weight"))?
            .clone();
        let final_ln_b = w
            .require(&join(clip_prefix, "final_layer_norm.bias"))?
            .clone();
        let text_projection = match &cfg.head {
            ClipHeadConfig::None => None,
            ClipHeadConfig::EosProjected { prefix, bias } => Some(lin(w, prefix, *bias)?),
            ClipHeadConfig::PerTokenProjected { prefix, bias } => {
                let has_bias = bias.unwrap_or_else(|| w.peek(&format!("{prefix}.bias")).is_some());
                Some(lin(w, prefix, has_bias)?)
            }
        };
        Ok(Self {
            token_embedding,
            position_embedding,
            layers,
            final_ln_w,
            final_ln_b,
            text_projection,
            cfg: cfg.clone(),
        })
    }

    pub fn config(&self) -> &ClipTextConfig {
        &self.cfg
    }
    pub fn token_embedding(&self) -> &TokenEmbedding {
        &self.token_embedding
    }
    pub fn position_embedding(&self) -> &TokenEmbedding {
        &self.position_embedding
    }
    pub fn layers(&self) -> &[ClipTextLayer] {
        &self.layers
    }
    pub fn final_ln_w(&self) -> &Array {
        &self.final_ln_w
    }
    pub fn final_ln_b(&self) -> &Array {
        &self.final_ln_b
    }
    pub fn text_projection(&self) -> Option<&AdaptableLinear> {
        self.text_projection.as_ref()
    }

    /// Quantize every projection (and optionally token/position embeddings, as FLUX does).
    pub fn quantize(&mut self, bits: i32, quantize_embeddings: bool) -> Result<()> {
        if quantize_embeddings {
            quantize_token_embedding(&mut self.token_embedding, bits, DEFAULT_GROUP_SIZE)?;
            quantize_token_embedding(&mut self.position_embedding, bits, DEFAULT_GROUP_SIZE)?;
        }
        for layer in &mut self.layers {
            for proj in layer.projections_mut() {
                proj.quantize(bits, None)?;
            }
        }
        if let Some(p) = &mut self.text_projection {
            p.quantize(bits, None)?;
        }
        Ok(())
    }

    /// Quantize every projection whose input width is group-aligned (leaving embeddings dense; SAM3).
    pub fn quantize_linears_if_aligned(&mut self, bits: i32) -> Result<()> {
        for layer in &mut self.layers {
            for proj in layer.projections_mut() {
                proj.quantize_if_aligned(bits, None)?;
            }
        }
        if let Some(p) = &mut self.text_projection {
            p.quantize_if_aligned(bits, None)?;
        }
        Ok(())
    }

    /// Quantize with caller-supplied per-layer / per-projection callbacks (SDXL iOS diagnostic hooks).
    pub fn quantize_with(
        &mut self,
        mut on_layer: impl FnMut(usize),
        mut on_layer_proj: impl FnMut(usize, &mut AdaptableLinear) -> Result<()>,
        mut on_text_proj: impl FnMut(&mut AdaptableLinear) -> Result<()>,
    ) -> Result<()> {
        for (layer_idx, layer) in self.layers.iter_mut().enumerate() {
            on_layer(layer_idx);
            for (proj_idx, proj) in layer.projections_mut().into_iter().enumerate() {
                on_layer_proj(proj_idx, proj)?;
            }
        }
        if let Some(p) = &mut self.text_projection {
            on_text_proj(p)?;
        }
        Ok(())
    }

    pub fn materialize_weights(&self) -> Result<()> {
        self.token_embedding.materialize_weights()?;
        self.position_embedding.materialize_weights()?;
        MlxExecPolicy::new().materialize_all([&self.final_ln_w, &self.final_ln_b])?;
        for layer in &self.layers {
            layer.materialize_weights()?;
        }
        if let Some(projection) = &self.text_projection {
            projection.materialize_weights()?;
        }
        Ok(())
    }

    /// Forward with default no-op hooks and no external padding mask.
    pub fn forward(&self, input_ids: &Array) -> Result<ClipTextOutput> {
        self.forward_with_hooks(input_ids, None, &NoopClipQuantum)
    }

    /// Forward with an explicit key-padding `attention_mask` (`1` = real, `0` = pad; SAM3).
    pub fn forward_with_padding_mask(
        &self,
        input_ids: &Array,
        attention_mask: &[i32],
    ) -> Result<ClipTextOutput> {
        self.forward_with_hooks(input_ids, Some(attention_mask), &NoopClipQuantum)
    }

    /// Full forward with optional key-padding mask and optional iOS quantum hooks.
    pub fn forward_with_hooks(
        &self,
        input_ids: &Array,
        attention_mask: Option<&[i32]>,
        hooks: &dyn ClipQuantumHooks,
    ) -> Result<ClipTextOutput> {
        let vocab = embedding_rows(&self.token_embedding, self.cfg.vocab_size);
        let max_pos = embedding_rows(&self.position_embedding, self.cfg.max_length);
        let (b, n) = validate_input_ids(input_ids, vocab, max_pos)?;
        let (dim, tok_dtype) =
            embedding_width_and_dtype(&self.token_embedding, self.cfg.model_dims);

        let _quantum_scope = hooks.open_scope()?;

        let embed_body = || -> Result<Array> {
            let tok = match &self.token_embedding {
                TokenEmbedding::Dense(w) => {
                    let ids_flat = input_ids.reshape(&[b * n])?;
                    w.take_axis(&ids_flat, 0)?.reshape(&[b, n, dim])?
                }
                _ => self.token_embedding.rows(input_ids)?,
            };
            let pos = match &self.position_embedding {
                TokenEmbedding::Dense(w) => {
                    let pos_idx = Array::from_slice(&(0..n).collect::<Vec<i32>>(), &[n]);
                    w.take_axis(&pos_idx, 0)?.reshape(&[1, n, dim])?
                }
                _ => {
                    let pos_idx = Array::from_slice(&(0..n).collect::<Vec<i32>>(), &[1, n]);
                    self.position_embedding.rows(&pos_idx)?
                }
            };
            Ok(add(&tok, &pos)?)
        };
        let mut x = match hooks.embeddings_quantum(b, n, dim, tok_dtype) {
            Some((label, scratch)) => crate::ios_quantum::run(label, scratch, embed_body)?,
            None => embed_body()?,
        };

        let additive_mask = match self.cfg.mask_mode {
            ClipMaskMode::CausalImplicit => None,
            ClipMaskMode::CausalAdditive => Some(causal_mask(n, x.dtype())?),
            ClipMaskMode::CausalPadding => {
                let padding = attention_mask.ok_or_else(|| {
                    Error::Msg("clip text: CausalPadding mask mode requires attention_mask".into())
                })?;
                Some(causal_padding_mask(n, padding))
            }
        };
        let split_attn_mlp = hooks.split_layer_attn_mlp();
        let mut hidden_states = Vec::with_capacity(self.layers.len());
        for (idx, layer) in self.layers.iter().enumerate() {
            let attn_mask = match &additive_mask {
                Some(m) => AttnMask::Additive(m),
                None => AttnMask::Causal,
            };
            x = match hooks.layer_quantum(idx, layer, b, n, x.dtype()) {
                Some((label, scratch)) => crate::ios_quantum::run(label, scratch, || {
                    layer.forward_with_mask(&x, attn_mask, split_attn_mlp)
                })?,
                None => layer.forward_with_mask(&x, attn_mask, split_attn_mlp)?,
            };
            hidden_states.push(x.clone());
        }

        let final_quantum = hooks.final_quantum(self, b, n, x.dtype());
        if let Some((label, scratch)) = final_quantum {
            crate::ios_quantum::before(label, scratch)?;
        }

        let last_hidden_state = layer_norm(
            &x,
            Some(&self.final_ln_w),
            Some(&self.final_ln_b),
            self.cfg.layer_norm_eps,
        )?;

        let (pooled, projected_tokens) = match &self.cfg.head {
            ClipHeadConfig::PerTokenProjected { .. } => {
                let proj = self.text_projection.as_ref().ok_or_else(|| {
                    Error::Msg("clip text: PerTokenProjected head missing projection".into())
                })?;
                let tokens = proj.forward(&last_hidden_state)?;
                // Per-token callers (SAM3) consume `projected_tokens`; still populate `pooled`
                // cleanly at EOS without extra work when unused.
                let pooled =
                    pool_eos_rows(&last_hidden_state, input_ids, b, n, dim, self.cfg.eos_pool)?;
                (pooled, Some(tokens))
            }
            ClipHeadConfig::EosProjected { .. } => {
                let pooled =
                    pool_eos_rows(&last_hidden_state, input_ids, b, n, dim, self.cfg.eos_pool)?;
                let proj = self.text_projection.as_ref().ok_or_else(|| {
                    Error::Msg("clip text: EosProjected head missing projection".into())
                })?;
                (proj.forward(&pooled)?, None)
            }
            ClipHeadConfig::None => (
                pool_eos_rows(&last_hidden_state, input_ids, b, n, dim, self.cfg.eos_pool)?,
                None,
            ),
        };

        if let Some((label, _)) = final_quantum {
            crate::ios_quantum::finish(label, &[&last_hidden_state, &pooled])?;
        }

        Ok(ClipTextOutput {
            last_hidden_state,
            hidden_states,
            pooled,
            projected_tokens,
        })
    }
}

fn embedding_width_and_dtype(emb: &TokenEmbedding, fallback_dim: i32) -> (i32, Dtype) {
    match emb {
        TokenEmbedding::Dense(w) => (w.shape()[1], w.dtype()),
        TokenEmbedding::Native(_, dt) => (fallback_dim, *dt),
        TokenEmbedding::Quantized {
            scales, group_size, ..
        } => (scales.shape()[1] * *group_size, scales.dtype()),
    }
}

/// Validate the public raw token input before any native embedding gather. Preserve integer
/// token dtypes, including HF's i64, without narrowing an out-of-range 64-bit token to i32.
fn validate_input_ids(input_ids: &Array, vocab: i32, max_pos: i32) -> Result<(i32, i32)> {
    let [batch, length] = input_ids.shape() else {
        return Err(Error::Msg(format!(
            "clip text: expected rank-2 token IDs, got {:?}",
            input_ids.shape()
        )));
    };
    if *batch <= 0 || *length <= 0 {
        return Err(Error::Msg(
            "clip text: token batch and sequence must be nonempty".into(),
        ));
    }
    if *length > max_pos {
        return Err(Error::Msg(format!(
            "clip text: sequence length {length} exceeds max_position_embeddings ({max_pos})"
        )));
    }
    if !matches!(
        input_ids.dtype(),
        Dtype::Int8
            | Dtype::Int16
            | Dtype::Int32
            | Dtype::Int64
            | Dtype::Uint8
            | Dtype::Uint16
            | Dtype::Uint32
            | Dtype::Uint64
    ) {
        return Err(Error::Msg("clip text: token IDs must be integers".into()));
    }
    let ids = input_ids.as_dtype(Dtype::Int64)?.reshape(&[-1])?;
    let values = ids
        .try_as_slice::<i64>()
        .map_err(|error| Error::Msg(format!("clip text: unreadable token IDs: {error}")))?;
    if let Some(id) = values.iter().find(|&&id| id < 0 || id >= i64::from(vocab)) {
        return Err(Error::Msg(format!(
            "clip text: token ID {id} is outside vocabulary 0..{vocab}"
        )));
    }
    Ok((*batch, *length))
}

fn embedding_rows(emb: &TokenEmbedding, fallback_rows: i32) -> i32 {
    match emb {
        TokenEmbedding::Dense(w) => w.shape()[0],
        TokenEmbedding::Native(_, _) => fallback_rows,
        TokenEmbedding::Quantized { wq, .. } => wq.shape()[0],
    }
}

fn pool_eos_rows(
    last_hidden_state: &Array,
    input_ids: &Array,
    b: i32,
    n: i32,
    dim: i32,
    strategy: EosPoolStrategy,
) -> Result<Array> {
    let ids_host = host_i32(input_ids)?;
    let mut gather = Vec::with_capacity(b as usize);
    for row in 0..b as usize {
        let r = &ids_host[row * n as usize..(row + 1) * n as usize];
        let pos = match strategy {
            EosPoolStrategy::FirstArgmax => first_argmax(r),
            EosPoolStrategy::Argmax => last_argmax(r),
        };
        gather.push(row as i32 * n + pos);
    }
    let gather = Array::from_slice(&gather, &[b]);
    Ok(last_hidden_state
        .reshape(&[b * n, dim])?
        .take_axis(&gather, 0)?)
}

/// Build the additive causal attention mask `[1, 1, N, N]` in `dtype` (`-6e4` for fp16, `-1e9` else).
pub fn causal_mask(n: i32, dtype: Dtype) -> Result<Array> {
    let nu = n as usize;
    let masked = if dtype == Dtype::Float16 {
        -6.0e4
    } else {
        -1.0e9
    };
    let mut m = vec![0f32; nu * nu];
    for i in 0..nu {
        for (j, slot) in m[i * nu..(i + 1) * nu].iter_mut().enumerate() {
            if j > i {
                *slot = masked;
            }
        }
    }
    Ok(Array::from_slice(&m, &[1, 1, n, n]).as_dtype(dtype)?)
}

/// Build the additive causal + key-padding attention mask `[1, 1, N, N]` (f32): position `i` may
/// attend to key `j` iff `j <= i` and `attention_mask[j] == 1`; otherwise `-1e9`.
pub fn causal_padding_mask(n: i32, attention_mask: &[i32]) -> Array {
    let nu = n as usize;
    let mut m = vec![0f32; nu * nu];
    for i in 0..nu {
        for (j, slot) in m[i * nu..(i + 1) * nu].iter_mut().enumerate() {
            let padded = attention_mask.get(j).copied().unwrap_or(1) == 0;
            if j > i || padded {
                *slot = -1.0e9;
            }
        }
    }
    Array::from_slice(&m, &[1, 1, n, n])
}

/// Index of the **first** maximal element (`np.argmax` / `mx.argmax` semantics). Empty → `0`.
pub fn first_argmax(ids: &[i32]) -> i32 {
    ids.iter()
        .enumerate()
        .fold((0i32, i32::MIN), |(best_i, best_v), (i, &v)| {
            if v > best_v {
                (i as i32, v)
            } else {
                (best_i, best_v)
            }
        })
        .0
}

fn last_argmax(ids: &[i32]) -> i32 {
    ids.iter()
        .enumerate()
        .max_by_key(|(_, &v)| v)
        .map(|(i, _)| i as i32)
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    #[test]
    fn raw_clip_token_ids_are_checked_before_embedding() {
        assert_eq!(
            validate_input_ids(&Array::from_slice(&[0i64, 99], &[1, 2]), 100, 16).unwrap(),
            (1, 2)
        );
        for id in [-1i64, 100, (1i64 << 32) + 1] {
            assert!(validate_input_ids(&Array::from_slice(&[id], &[1, 1]), 100, 16).is_err());
        }
        assert!(validate_input_ids(&Array::from_slice(&[u64::MAX], &[1, 1]), 100, 16).is_err());
        assert!(validate_input_ids(&Array::from_slice(&[1i32], &[1]), 100, 16).is_err());
        assert!(validate_input_ids(&Array::from_slice(&[1f32], &[1, 1]), 100, 16).is_err());
    }

    use super::*;

    #[test]
    fn first_argmax_picks_first_max_on_ties() {
        assert_eq!(first_argmax(&[1, 49407, 5, 49407]), 1);
        assert_eq!(first_argmax(&[3, 3, 3]), 0);
        assert_eq!(first_argmax(&[1, 2, 3]), 2);
        assert_eq!(first_argmax(&[]), 0);
    }

    #[test]
    fn causal_mask_is_lower_triangular() {
        let m = causal_mask(3, Dtype::Float32).unwrap();
        let v = m.reshape(&[9]).unwrap();
        let s = v.as_slice::<f32>();
        assert_eq!(s[0], 0.0);
        assert_eq!(s[1], -1e9);
        assert_eq!(s[2], -1e9);
        assert_eq!(s[3], 0.0);
        assert_eq!(s[4], 0.0);
        assert_eq!(s[5], -1e9);
        assert_eq!(s[6], 0.0);
        assert_eq!(s[8], 0.0);
    }

    #[test]
    fn causal_padding_mask_blocks_future_and_padding() {
        let m = causal_padding_mask(3, &[1, 1, 0]);
        let s = m.reshape(&[9]).unwrap();
        let v = s.as_slice::<f32>();
        assert_eq!(v[0], 0.0);
        assert_eq!(v[1], -1e9);
        assert_eq!(v[3], 0.0);
        assert_eq!(v[4], 0.0);
        assert_eq!(v[2], -1e9);
        assert_eq!(v[8], -1e9);
        assert_eq!(v[6], 0.0);
    }

    #[test]
    fn clip_text_config_presets_match_architectures() {
        let l = ClipTextConfig::clip_l_77();
        assert_eq!(
            (l.num_layers, l.model_dims, l.num_heads, l.max_length),
            (12, 768, 12, 77)
        );
        assert_eq!(l.activation, ClipActivation::QuickGelu);
        assert_eq!(l.head, ClipHeadConfig::None);

        let g = ClipTextConfig::openclip_bigg_77();
        assert_eq!(
            (g.num_layers, g.model_dims, g.num_heads, g.max_length),
            (32, 1280, 20, 77)
        );
        assert_eq!(g.activation, ClipActivation::GeluExact);
        assert_eq!(g.projection_dim, Some(1280));

        let sam3 = ClipTextConfig::sam3_clip_h_32("detector_model.text_projection");
        assert_eq!(
            (
                sam3.num_layers,
                sam3.model_dims,
                sam3.num_heads,
                sam3.max_length
            ),
            (24, 1024, 16, 32)
        );
        assert_eq!(sam3.mask_mode, ClipMaskMode::CausalPadding);
    }
}
