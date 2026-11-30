//! Shared MLX T5 v1.1 / UMT5 encoder tower (`SW-7004`).
//!
//! Unifies the HF T5 v1.1 encoder (FLUX, Chroma, Mochi, SD3, Supra2) and the Wan-layout UMT5-XXL
//! encoder (Wan, Krea-Realtime, SCAIL-2, Bernini) behind one parameterized implementation:
//! - Geometry: `num_layers`, `num_heads`, `head_dim`, `num_buckets`, `max_distance`, `layer_norm_eps`.
//! - Relative position bias: [`RelPosBiasMode::SharedLayer0`] (HF T5) vs [`RelPosBiasMode::PerLayer`] (UMT5).
//! - Key layout: [`T5KeyLayout::Hf`] (`shared`, `encoder.block.{i}.layer.*`, `encoder.final_layer_norm`)
//!   vs [`T5KeyLayout::WanMlx`] (`token_embedding`, `blocks.{i}.*`, `norm`).
//! - Feed-forward: [`T5FfnSpec::GatedGeluTanh`], [`T5FfnSpec::UngatedRelu`], [`T5FfnSpec::UngatedGeluTanh`].
//! - RMSNorm mode: [`T5NormMode::HandRolledF32KeepDtype`] (FLUX/Chroma/SD3/Mochi/Supra2 bit-exact
//!   hand-rolled sequence) vs [`T5NormMode::FastRmsNormF32`] (Wan UMT5 `mlx_rs::fast::rms_norm` f32).
//! - Windowed block residency ([`T5BlockStream`]) and load-time block-by-block Q4/Q8 draining.

use mlx_rs::fast::rms_norm;
use mlx_rs::ops::{add, multiply, power, subtract};
use mlx_rs::{Array, Dtype};

use crate::adapters::AdaptableLinear;
use crate::array::scalar;
use crate::attention::AttentionOp;
use crate::exec_policy::MlxExecPolicy;
use crate::nn::{gelu_tanh, TokenEmbedding};
use crate::quant::{quantize_cached as quantize, DEFAULT_GROUP_SIZE};
use crate::weights::{join, Weights};
use crate::{CancelFlag, Error, Result, WeightsSource};
use gen_core::exec_policy::ExecPolicy as _;

/// T5-XXL's encoder depth.
pub const T5_BLOCKS: usize = 24;

/// Encoder depth and attention-head count of a T5 v1.1 encoder.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct T5Geometry {
    pub blocks: usize,
    pub heads: i32,
}

impl T5Geometry {
    /// T5-v1.1-XXL — the FLUX / Chroma / SD3 / Mochi encoder.
    pub const XXL: Self = Self {
        blocks: T5_BLOCKS,
        heads: 64,
    };

    /// Flan-T5-Base — the Supra2 encoder (12 blocks × 12 heads).
    pub const FLAN_BASE: Self = Self {
        blocks: 12,
        heads: 12,
    };
}

/// Whether relative-position attention bias is shared from block 0 (T5) or owned per block (UMT5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelPosBiasMode {
    SharedLayer0,
    PerLayer,
}

/// On-disk checkpoint key layout for T5 / UMT5 weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T5KeyLayout {
    /// HuggingFace T5 layout (`shared`, `encoder.block.{i}.layer.{0,1}.*`, `encoder.final_layer_norm`).
    Hf,
    /// Wan MLX converted UMT5 layout (`token_embedding`, `blocks.{i}.{norm1,norm2,attn,ffn,pos_embedding}`, `norm`).
    WanMlx,
}

/// T5 feed-forward block structure and activation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T5FfnSpec {
    /// Gated tanh-GELU: `wo(gelu_tanh(wi_0(x)) * wi_1(x))` (Hf) or `fc2(fc1(x) * gelu_tanh(gate_proj(x)))` (WanMlx).
    GatedGeluTanh,
    /// Legacy ungated ReLU: `wo(relu(wi(x)))` (Hf).
    UngatedRelu,
    /// Legacy ungated tanh-GELU: `wo(gelu_tanh(wi(x)))` (Hf).
    UngatedGeluTanh,
}

/// T5 RMSNorm implementation mode, preserving per-family bit-exact parity baselines.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum T5NormMode {
    /// Hand-rolled `weight * (x * rsqrt(mean(power(x, 2)) + eps))` matching the mflux fork bit-exact
    /// (`power(x, 2)` promotes via f32 scalar `2.0`).
    HandRolledF32KeepDtype,
    /// Fused `mlx_rs::fast::rms_norm(x, weight_f32, eps)` matching the Wan `mlx_video` reference bit-exact.
    FastRmsNormF32,
}

/// Full configuration for the shared MLX T5 / UMT5 encoder tower.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct T5Config {
    pub num_layers: usize,
    pub num_heads: i32,
    /// Explicit per-head dimension when `Some`; inferred from projection width / `num_heads` when `None`.
    pub head_dim: Option<i32>,
    pub num_buckets: i32,
    pub max_distance: f32,
    pub layer_norm_eps: f32,
    pub rel_pos_bias: RelPosBiasMode,
    pub key_layout: T5KeyLayout,
    pub ffn: T5FfnSpec,
    pub norm_mode: T5NormMode,
    /// Whether token-embedding lookups upcast to f32 immediately (Wan) or preserve native weight dtype (FLUX).
    pub embed_f32: bool,
    /// Whether relative-position bias tables upcast to f32 on load (Wan) or stay native (FLUX).
    pub pos_bias_f32: bool,
}

impl T5Config {
    /// Standard HF `google/t5-v1_1-xxl` (FLUX, Chroma, Mochi, SD3).
    pub const fn t5_v1_1_xxl() -> Self {
        Self::hf_with_geometry(T5Geometry::XXL)
    }

    /// Standard HF `google/flan-t5-base` (Supra2: 12 blocks × 12 heads).
    pub const fn flan_t5_base() -> Self {
        Self::hf_with_geometry(T5Geometry::FLAN_BASE)
    }

    /// Standard HF T5 v1.1 gated-GELU config for any `(blocks, heads)` geometry.
    pub const fn hf_with_geometry(geometry: T5Geometry) -> Self {
        Self {
            num_layers: geometry.blocks,
            num_heads: geometry.heads,
            head_dim: None,
            num_buckets: 32,
            max_distance: 128.0,
            layer_norm_eps: 1e-6,
            rel_pos_bias: RelPosBiasMode::SharedLayer0,
            key_layout: T5KeyLayout::Hf,
            ffn: T5FfnSpec::GatedGeluTanh,
            norm_mode: T5NormMode::HandRolledF32KeepDtype,
            embed_f32: false,
            pos_bias_f32: false,
        }
    }

    /// Wan converted MLX UMT5-XXL config (`blocks.{i}.*`, per-layer rel-pos bias, fast f32 RMSNorm).
    pub const fn umt5_wan_mlx(
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        num_buckets: usize,
    ) -> Self {
        Self {
            num_layers,
            num_heads: num_heads as i32,
            head_dim: Some(head_dim as i32),
            num_buckets: num_buckets as i32,
            max_distance: 128.0,
            layer_norm_eps: 1e-6,
            rel_pos_bias: RelPosBiasMode::PerLayer,
            key_layout: T5KeyLayout::WanMlx,
            ffn: T5FfnSpec::GatedGeluTanh,
            norm_mode: T5NormMode::FastRmsNormF32,
            embed_f32: true,
            pos_bias_f32: true,
        }
    }
}

/// T5's relative-attention-bias table has logical width 64, so group 128 cannot pack it cleanly.
/// Only 32 and 64 are admissible for HF T5 packed quantization.
pub fn validate_t5_group_size(group_size: i32) -> Result<()> {
    if matches!(group_size, 32 | 64) {
        Ok(())
    } else {
        Err(Error::Msg(format!(
            "T5 quantization group size must be 32 or 64, got {group_size}"
        )))
    }
}

/// Quantize a [`TokenEmbedding`] in place at an explicit `(bits, group_size)` (packing from bf16,
/// matching the offline converter's affine quantization). No-op if already quantized or native.
pub(crate) fn quantize_token_embedding(
    emb: &mut TokenEmbedding,
    bits: i32,
    group_size: i32,
) -> Result<()> {
    if let TokenEmbedding::Dense(w) = emb {
        let (wq, scales, biases) = quantize(&w.as_dtype(Dtype::Bfloat16)?, group_size, bits)?;
        *emb = TokenEmbedding::Quantized {
            wq,
            scales,
            biases,
            group_size,
            bits,
        };
    }
    Ok(())
}

/// Build an additive `[1, 1, 1, L]` f32 key-padding mask from a `[1, L]` 0/1 mask (`1` = keep,
/// `0` = pad) using `mask_fill` (e.g. `-3.389e38` for Wan UMT5).
pub fn additive_mask_from_01(mask: &Array, mask_fill: f32) -> Result<Array> {
    let m = mask.as_dtype(Dtype::Float32)?;
    let seq = mask.shape()[1];
    let add = multiply(&subtract(&m, scalar(1.0))?, scalar(-mask_fill))?;
    Ok(add.reshape(&[1, 1, 1, seq])?)
}

/// A reopenable description of a T5 encoder's blocks for rung-4 windowed residency.
#[derive(Clone)]
pub struct T5BlockStream {
    source: WeightsSource,
    prefix: String,
    group_size: i32,
    cfg: T5Config,
}

impl T5BlockStream {
    pub fn new(source: WeightsSource, prefix: &str, group_size: i32) -> Result<Self> {
        Self::with_config(source, prefix, group_size, T5Config::t5_v1_1_xxl())
    }

    pub fn with_config(
        source: WeightsSource,
        prefix: &str,
        group_size: i32,
        cfg: T5Config,
    ) -> Result<Self> {
        validate_t5_group_size(group_size)?;
        if cfg.num_layers == 0 || cfg.num_heads <= 0 {
            return Err(Error::Msg(format!("t5: invalid config {cfg:?}")));
        }
        Ok(Self {
            source,
            prefix: prefix.to_owned(),
            group_size,
            cfg,
        })
    }

    pub fn n_blocks(&self) -> usize {
        self.cfg.num_layers
    }

    fn open(&self) -> Result<Weights> {
        match &self.source {
            WeightsSource::Dir(dir) => Weights::from_dir(dir),
            WeightsSource::File(file) => Weights::from_file(file),
        }
    }

    fn materialize(&self, view: &mut Weights, index: usize) -> Result<T5Block> {
        if index >= self.cfg.num_layers {
            return Err(Error::Msg(format!(
                "t5 block stream: block {index} is outside the {}-block encoder",
                self.cfg.num_layers
            )));
        }
        let block = T5Block::from_weights(
            view,
            &self.prefix,
            index,
            self.group_size,
            &self.cfg,
            &default_t5_linear,
        )?;
        view.materialize_accessed()?;
        view.remove_accessed();
        Ok(block)
    }
}

fn default_t5_linear(w: &Weights, base: &str, group_size: i32) -> Result<AdaptableLinear> {
    crate::quant::lin(w, base, false, group_size)
}

/// Shared T5 / UMT5 encoder tower.
pub struct T5TextEncoder {
    shared: TokenEmbedding,
    blocks: Vec<T5Block>,
    final_ln_w: Array,
    cfg: T5Config,
    block_stream: Option<T5BlockStream>,
}

impl T5TextEncoder {
    /// Load an HF T5-v1.1-XXL encoder at [`DEFAULT_GROUP_SIZE`].
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Self::from_weights_with_group_size(w, prefix, DEFAULT_GROUP_SIZE)
    }

    /// Load an HF T5-v1.1-XXL encoder at an explicit affine group size (`32` or `64`).
    pub fn from_weights_with_group_size(
        w: &Weights,
        prefix: &str,
        group_size: i32,
    ) -> Result<Self> {
        Self::from_weights_with_geometry(w, prefix, group_size, T5Geometry::XXL)
    }

    /// Load an HF T5 v1.1 encoder of any `(blocks, heads)` geometry.
    pub fn from_weights_with_geometry(
        w: &Weights,
        prefix: &str,
        group_size: i32,
        geometry: T5Geometry,
    ) -> Result<Self> {
        Self::from_weights_with_config(w, prefix, group_size, &T5Config::hf_with_geometry(geometry))
    }

    /// Load a T5 or UMT5 encoder described by `cfg` using the shared packed-detect linear loader.
    pub fn from_weights_with_config(
        w: &Weights,
        prefix: &str,
        group_size: i32,
        cfg: &T5Config,
    ) -> Result<Self> {
        Self::from_weights_with_linear_loader(w, prefix, group_size, cfg, default_t5_linear)
    }

    /// Load a T5 or UMT5 encoder using a caller-provided linear constructor (defaults to
    /// `mlx_gen::quant::lin(..., false, group_size)`).
    pub fn from_weights_with_linear_loader(
        w: &Weights,
        prefix: &str,
        group_size: i32,
        cfg: &T5Config,
        lin: impl Fn(&Weights, &str, i32) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        if cfg.key_layout == T5KeyLayout::Hf {
            validate_t5_group_size(group_size)?;
        }
        if cfg.num_layers == 0 || cfg.num_heads <= 0 {
            return Err(Error::Msg(format!("t5: invalid config {cfg:?}")));
        }
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(T5Block::from_weights(w, prefix, i, group_size, cfg, &lin)?);
        }
        let shared_key = match cfg.key_layout {
            T5KeyLayout::Hf => join(prefix, "shared"),
            T5KeyLayout::WanMlx => join(prefix, "token_embedding"),
        };
        let shared = crate::quant::embedding(w, &shared_key, group_size)?;
        let final_ln_w = load_norm_weight(
            w,
            &match cfg.key_layout {
                T5KeyLayout::Hf => join(prefix, "encoder.final_layer_norm.weight"),
                T5KeyLayout::WanMlx => join(prefix, "norm.weight"),
            },
            cfg.norm_mode,
        )?;
        Ok(Self {
            shared,
            blocks,
            final_ln_w,
            cfg: *cfg,
            block_stream: None,
        })
    }

    /// Load and pack a T5 / UMT5 encoder block-by-block while draining each block's dense source
    /// keys from `w` immediately after forcing the quantized packs (Wan sc-12831 / sc-11030).
    ///
    /// Only the 7 block projection/FFN linears per block are quantized (token embedding, norms, and
    /// position-bias tables stay dense).
    pub fn from_weights_quantized_drained(
        w: &mut Weights,
        prefix: &str,
        cfg: &T5Config,
        bits: i32,
        group_size: i32,
    ) -> Result<Self> {
        if cfg.num_layers == 0 || cfg.num_heads <= 0 {
            return Err(Error::Msg(format!("t5: invalid config {cfg:?}")));
        }
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            let mut block =
                T5Block::from_weights(w, prefix, i, DEFAULT_GROUP_SIZE, cfg, &default_t5_linear)?;
            w.materialize_accessed()?;
            block.quantize_projections_only(bits, group_size)?;
            let mut arrays = vec![block.attn.ln_w.clone(), block.ff.ln_w.clone()];
            if let Some(rel_bias) = &block.attn.rel_bias {
                rel_bias.materialize_weights()?;
            }
            block.push_quant_arrays(&mut arrays);
            MlxExecPolicy::new().materialize_all(arrays.iter())?;
            let drain_prefix = match cfg.key_layout {
                T5KeyLayout::Hf => format!("{}.", join(prefix, &format!("encoder.block.{i}"))),
                T5KeyLayout::WanMlx => format!("{}.", join(prefix, &format!("blocks.{i}"))),
            };
            w.remove_prefix(&drain_prefix);
            blocks.push(block);
        }
        let shared_key = match cfg.key_layout {
            T5KeyLayout::Hf => join(prefix, "shared"),
            T5KeyLayout::WanMlx => join(prefix, "token_embedding"),
        };
        let shared = crate::quant::embedding(w, &shared_key, group_size)?;
        let final_ln_w = load_norm_weight(
            w,
            &match cfg.key_layout {
                T5KeyLayout::Hf => join(prefix, "encoder.final_layer_norm.weight"),
                T5KeyLayout::WanMlx => join(prefix, "norm.weight"),
            },
            cfg.norm_mode,
        )?;
        w.materialize_accessed()?;
        Ok(Self {
            shared,
            blocks,
            final_ln_w,
            cfg: *cfg,
            block_stream: None,
        })
    }

    pub fn config(&self) -> &T5Config {
        &self.cfg
    }

    /// Arm snapshot-backed reconstruction of the encoder blocks (rung 4, text-encoder scope), then
    /// evict the resident stack.
    pub fn with_block_stream(mut self, stream: T5BlockStream) -> Result<Self> {
        if stream.n_blocks() != self.blocks.len() {
            return Err(Error::Msg(format!(
                "t5 block stream: declared {} blocks against a {}-block encoder",
                stream.n_blocks(),
                self.blocks.len()
            )));
        }
        self.blocks.clear();
        self.block_stream = Some(stream);
        Ok(self)
    }

    pub fn is_streamable(&self) -> bool {
        self.block_stream.is_some()
    }

    pub fn resident_block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.quantize_with_group_size(bits, DEFAULT_GROUP_SIZE)
    }

    /// Pack the complete quantizable HF T5 surface (shared embedding + all block linears + rel-pos
    /// bias) at an explicit affine group size. Refuses if a block stream is already armed.
    pub fn quantize_with_group_size(&mut self, bits: i32, group_size: i32) -> Result<()> {
        validate_t5_group_size(group_size)?;
        if self.is_streamable() && self.blocks.is_empty() {
            return Err(Error::Unsupported(
                "t5: cannot quantize after the encoder block stream is armed — the resident stack \
                 is evicted, so the block linears would be silently skipped. Quantize first, then \
                 call with_block_stream"
                    .to_owned(),
            ));
        }
        quantize_token_embedding(&mut self.shared, bits, group_size)?;
        for block in &mut self.blocks {
            block.quantize(bits, group_size)?;
        }
        Ok(())
    }

    /// `tokens`: `[B, L]` int32. Returns T5 sequence embeddings `[B, L, d_model]` (unmasked).
    pub fn forward(&self, tokens: &Array) -> Result<Array> {
        self.forward_masked(tokens, None)
    }

    /// Forward with an optional additive key-padding `mask` (broadcastable to `[B, heads, L, L]`).
    pub fn forward_masked(&self, tokens: &Array, mask: Option<&Array>) -> Result<Array> {
        self.forward_masked_windowed(tokens, mask, None, &CancelFlag::new())
    }

    /// Forward with an optional additive `mask` and optional unpadded prefix slice length
    /// (`Some(seq_len)` returns `[seq_len, d_model]` for batch 1, as Wan's `encode` expects).
    pub fn forward_with_options(
        &self,
        tokens: &Array,
        mask: Option<&Array>,
        slice_unpadded: Option<i32>,
    ) -> Result<Array> {
        let embeds = self.forward_masked(tokens, mask)?;
        match slice_unpadded {
            Some(seq_len) => {
                let dim = embeds.shape()[2];
                let flat = embeds.reshape(&[embeds.shape()[1], dim])?;
                let idx = Array::from_slice(&(0..seq_len).collect::<Vec<i32>>(), &[seq_len]);
                Ok(flat.take_axis(&idx, 0)?)
            }
            None => Ok(embeds),
        }
    }

    /// Per-stage capture for parity bisection: returns hidden states after token embedding, after
    /// each block, and after the final norm.
    pub fn forward_capture(&self, tokens: &Array, mask: Option<&Array>) -> Result<Vec<Array>> {
        let mut hidden = self.embed_tokens(tokens)?;
        let seq_len = hidden.shape()[1];
        let buckets = self.bucket_grid(seq_len);
        let shared_bias = if self.cfg.rel_pos_bias == RelPosBiasMode::SharedLayer0 {
            self.blocks
                .first()
                .map(|b0| b0.attn.position_bias(&buckets))
                .transpose()?
        } else {
            None
        };
        let mut stages = Vec::with_capacity(self.blocks.len() + 2);
        stages.push(hidden.clone());
        for block in &self.blocks {
            hidden = block.forward(&hidden, mask, shared_bias.as_ref(), &buckets, &self.cfg)?;
            stages.push(hidden.clone());
        }
        stages.push(apply_t5_norm(
            &hidden,
            &self.final_ln_w,
            self.cfg.layer_norm_eps,
            self.cfg.norm_mode,
        )?);
        Ok(stages)
    }

    /// [`Self::forward_masked`] with an optional rung-4 block window.
    pub fn forward_masked_windowed(
        &self,
        tokens: &Array,
        mask: Option<&Array>,
        window: Option<usize>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let hidden = self.embed_tokens(tokens)?;
        let seq_len = hidden.shape()[1];
        let buckets = self.bucket_grid(seq_len);
        let hidden = match window {
            None => {
                if self.block_stream.is_some() && self.blocks.is_empty() {
                    return Err(Error::Unsupported(
                        "t5: a deferred encoder requires an explicit block window".to_owned(),
                    ));
                }
                let mut hidden = hidden;
                let shared_bias = if self.cfg.rel_pos_bias == RelPosBiasMode::SharedLayer0 {
                    self.blocks
                        .first()
                        .map(|b0| b0.attn.position_bias(&buckets))
                        .transpose()?
                } else {
                    None
                };
                for block in &self.blocks {
                    hidden =
                        block.forward(&hidden, mask, shared_bias.as_ref(), &buckets, &self.cfg)?;
                }
                hidden
            }
            Some(size) => {
                let stream = self.block_stream.as_ref().ok_or_else(|| {
                    Error::Unsupported(
                        "t5: a bounded encoder window needs a snapshot-backed block stream"
                            .to_owned(),
                    )
                })?;
                if !self.blocks.is_empty() {
                    return Err(Error::Msg(
                        "t5: a windowed encode ran against a stack that still holds resident blocks \
                         — the bound would not hold"
                            .to_owned(),
                    ));
                }
                let shared_bias = if self.cfg.rel_pos_bias == RelPosBiasMode::SharedLayer0 {
                    let mut view = stream.open()?;
                    let block0 = stream.materialize(&mut view, 0)?;
                    let bias = block0.attn.position_bias(&buckets)?;
                    crate::exec_policy::materialize(&bias)?;
                    drop(block0);
                    drop(view);
                    mlx_rs::memory::clear_cache();
                    Some(bias)
                } else {
                    None
                };
                let plan = crate::block_residency::BlockPlan::new(stream.n_blocks(), size)?;
                crate::block_residency::run_windowed(
                    &plan,
                    cancel,
                    hidden,
                    || stream.open(),
                    |mut hidden, view, range| {
                        for i in range {
                            let block = stream.materialize(view, i)?;
                            hidden = block
                                .forward(&hidden, mask, shared_bias.as_ref(), &buckets, &self.cfg)
                                .map_err(|error| {
                                    Error::Msg(format!(
                                        "t5 block stream: block {i} forward: {error}"
                                    ))
                                })?;
                        }
                        Ok(hidden)
                    },
                    crate::exec_policy::materialize,
                )?
            }
        };
        apply_t5_norm(
            &hidden,
            &self.final_ln_w,
            self.cfg.layer_norm_eps,
            self.cfg.norm_mode,
        )
    }

    fn embed_tokens(&self, tokens: &Array) -> Result<Array> {
        if self.cfg.embed_f32 {
            self.shared.forward(tokens)
        } else {
            self.shared.rows(tokens)
        }
    }

    fn bucket_grid(&self, seq_len: i32) -> Array {
        let buckets =
            relative_position_buckets(seq_len, self.cfg.num_buckets, self.cfg.max_distance);
        Array::from_slice(&buckets, &[seq_len, seq_len])
    }
}

struct T5Block {
    attn: T5Attention,
    ff: T5FeedForward,
}

impl T5Block {
    fn from_weights(
        w: &Weights,
        root_prefix: &str,
        index: usize,
        group_size: i32,
        cfg: &T5Config,
        lin: &impl Fn(&Weights, &str, i32) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let block_prefix = match cfg.key_layout {
            T5KeyLayout::Hf => join(root_prefix, &format!("encoder.block.{index}")),
            T5KeyLayout::WanMlx => join(root_prefix, &format!("blocks.{index}")),
        };
        Ok(Self {
            attn: T5Attention::from_weights(
                w,
                root_prefix,
                &block_prefix,
                index,
                group_size,
                cfg,
                lin,
            )?,
            ff: T5FeedForward::from_weights(w, &block_prefix, group_size, cfg, lin)?,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        mask: Option<&Array>,
        shared_bias: Option<&Array>,
        buckets: &Array,
        cfg: &T5Config,
    ) -> Result<Array> {
        let hidden = self.attn.forward(hidden, mask, shared_bias, buckets, cfg)?;
        self.ff.forward(&hidden, cfg)
    }

    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        self.attn.quantize(bits, group_size, true)?;
        self.ff.quantize(bits, group_size)?;
        Ok(())
    }

    fn quantize_projections_only(&mut self, bits: i32, group_size: i32) -> Result<()> {
        self.attn.quantize(bits, group_size, false)?;
        self.ff.quantize(bits, group_size)?;
        Ok(())
    }

    fn push_quant_arrays(&self, out: &mut Vec<Array>) {
        self.attn.push_quant_arrays(out);
        self.ff.push_quant_arrays(out);
    }
}

struct T5Attention {
    ln_w: Array,
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    o: AdaptableLinear,
    rel_bias: Option<TokenEmbedding>,
    heads: i32,
    head_dim: Option<i32>,
}

impl T5Attention {
    fn from_weights(
        w: &Weights,
        root_prefix: &str,
        block_prefix: &str,
        index: usize,
        group_size: i32,
        cfg: &T5Config,
        lin: &impl Fn(&Weights, &str, i32) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let (ln_key, q_key, k_key, v_key, o_key, rel_key) = match cfg.key_layout {
            T5KeyLayout::Hf => {
                let l0 = join(block_prefix, "layer.0");
                (
                    join(&l0, "layer_norm.weight"),
                    join(&l0, "SelfAttention.q"),
                    join(&l0, "SelfAttention.k"),
                    join(&l0, "SelfAttention.v"),
                    join(&l0, "SelfAttention.o"),
                    join(&l0, "SelfAttention.relative_attention_bias"),
                )
            }
            T5KeyLayout::WanMlx => (
                join(block_prefix, "norm1.weight"),
                join(block_prefix, "attn.q"),
                join(block_prefix, "attn.k"),
                join(block_prefix, "attn.v"),
                join(block_prefix, "attn.o"),
                join(block_prefix, "pos_embedding.embedding"),
            ),
        };

        let needs_rel_bias = match cfg.rel_pos_bias {
            RelPosBiasMode::SharedLayer0 => index == 0,
            RelPosBiasMode::PerLayer => true,
        };
        let rel_bias = if needs_rel_bias {
            let base = if cfg.key_layout == T5KeyLayout::Hf
                && w.get(&format!("{rel_key}.weight")).is_none()
            {
                join(
                    root_prefix,
                    "encoder.block.0.layer.0.SelfAttention.relative_attention_bias",
                )
            } else {
                rel_key
            };
            let emb = if cfg.pos_bias_f32 {
                crate::quant::embedding_compute(w, &base, Dtype::Float32)?
            } else {
                crate::quant::embedding(w, &base, group_size)?
            };
            Some(emb)
        } else {
            None
        };

        Ok(Self {
            ln_w: load_norm_weight(w, &ln_key, cfg.norm_mode)?,
            q: lin(w, &q_key, group_size)?,
            k: lin(w, &k_key, group_size)?,
            v: lin(w, &v_key, group_size)?,
            o: lin(w, &o_key, group_size)?,
            rel_bias,
            heads: cfg.num_heads,
            head_dim: cfg.head_dim,
        })
    }

    fn forward(
        &self,
        hidden: &Array,
        mask: Option<&Array>,
        shared_bias: Option<&Array>,
        buckets: &Array,
        cfg: &T5Config,
    ) -> Result<Array> {
        let normed = apply_t5_norm(hidden, &self.ln_w, cfg.layer_norm_eps, cfg.norm_mode)?;
        let q = shape_t5(&self.q.forward(&normed)?, self.heads, self.head_dim)?;
        let k = shape_t5(&self.k.forward(&normed)?, self.heads, self.head_dim)?;
        let v = shape_t5(&self.v.forward(&normed)?, self.heads, self.head_dim)?;
        let owned_bias;
        let bias = match shared_bias {
            Some(b) => b,
            None => {
                owned_bias = self.position_bias(buckets)?;
                &owned_bias
            }
        };
        let attn = unshape_t5(&AttentionOp::attend_rel_pos_bias_bhsd(
            &q, &k, &v, bias, 1.0, mask,
        )?)?;
        Ok(add(hidden, &self.o.forward(&attn)?)?)
    }

    fn position_bias(&self, buckets: &Array) -> Result<Array> {
        let rel_bias = self.rel_bias.as_ref().ok_or_else(|| {
            Error::Msg(
                "t5: position_bias requested on block without relative_attention_bias".into(),
            )
        })?;
        let seq = buckets.shape()[0];
        let values = match self.head_dim {
            Some(_) => {
                // Wan UMT5 path: flatten [L, L] → [L*L] gather in f32 → reshape [L, L, H] → [1, H, L, L].
                let flat = buckets.reshape(&[seq * seq])?;
                let embeds = rel_bias.forward(&flat)?;
                let heads = embeds.shape()[1];
                embeds.reshape(&[seq, seq, heads])?
            }
            None => rel_bias.rows(buckets)?,
        };
        Ok(values.transpose_axes(&[2, 0, 1])?.expand_dims(0)?)
    }

    fn quantize(&mut self, bits: i32, group_size: i32, quantize_rel_bias: bool) -> Result<()> {
        for lin in [&mut self.q, &mut self.k, &mut self.v, &mut self.o] {
            if lin.fp8_base().is_none() && lin.convrot_base().is_none() {
                lin.quantize(bits, Some(group_size))?;
            }
        }
        if quantize_rel_bias {
            if let Some(rel_bias) = &mut self.rel_bias {
                quantize_token_embedding(rel_bias, bits, group_size)?;
            }
        }
        Ok(())
    }

    fn push_quant_arrays(&self, out: &mut Vec<Array>) {
        for lin in [&self.q, &self.k, &self.v, &self.o] {
            if let Some((wq, scales, biases, _, _, _)) = lin.quantized_params() {
                out.push(wq.clone());
                out.push(scales.clone());
                out.push(biases.clone());
            }
        }
    }
}

struct T5FeedForward {
    ln_w: Array,
    wi0: AdaptableLinear,
    wi1: Option<AdaptableLinear>,
    wo: AdaptableLinear,
}

impl T5FeedForward {
    fn from_weights(
        w: &Weights,
        block_prefix: &str,
        group_size: i32,
        cfg: &T5Config,
        lin: &impl Fn(&Weights, &str, i32) -> Result<AdaptableLinear>,
    ) -> Result<Self> {
        let (ln_key, wi0_key, wi1_key, wo_key) = match (cfg.key_layout, cfg.ffn) {
            (T5KeyLayout::Hf, T5FfnSpec::GatedGeluTanh) => {
                let l1 = join(block_prefix, "layer.1");
                (
                    join(&l1, "layer_norm.weight"),
                    join(&l1, "DenseReluDense.wi_0"),
                    Some(join(&l1, "DenseReluDense.wi_1")),
                    join(&l1, "DenseReluDense.wo"),
                )
            }
            (T5KeyLayout::Hf, T5FfnSpec::UngatedRelu | T5FfnSpec::UngatedGeluTanh) => {
                let l1 = join(block_prefix, "layer.1");
                (
                    join(&l1, "layer_norm.weight"),
                    join(&l1, "DenseReluDense.wi"),
                    None,
                    join(&l1, "DenseReluDense.wo"),
                )
            }
            (T5KeyLayout::WanMlx, _) => (
                join(block_prefix, "norm2.weight"),
                join(block_prefix, "ffn.gate_proj"),
                Some(join(block_prefix, "ffn.fc1")),
                join(block_prefix, "ffn.fc2"),
            ),
        };
        Ok(Self {
            ln_w: load_norm_weight(w, &ln_key, cfg.norm_mode)?,
            wi0: lin(w, &wi0_key, group_size)?,
            wi1: wi1_key.map(|k| lin(w, &k, group_size)).transpose()?,
            wo: lin(w, &wo_key, group_size)?,
        })
    }

    fn forward(&self, hidden: &Array, cfg: &T5Config) -> Result<Array> {
        let normed = apply_t5_norm(hidden, &self.ln_w, cfg.layer_norm_eps, cfg.norm_mode)?;
        let activated = match cfg.ffn {
            T5FfnSpec::GatedGeluTanh => {
                let gate = gelu_tanh(&self.wi0.forward(&normed)?)?;
                let up = self
                    .wi1
                    .as_ref()
                    .ok_or_else(|| Error::Msg("t5: gated FFN missing second projection".into()))?
                    .forward(&normed)?;
                if cfg.key_layout == T5KeyLayout::WanMlx {
                    multiply(&up, &gate)?
                } else {
                    multiply(&gate, &up)?
                }
            }
            T5FfnSpec::UngatedRelu => mlx_rs::nn::relu(&self.wi0.forward(&normed)?)?,
            T5FfnSpec::UngatedGeluTanh => gelu_tanh(&self.wi0.forward(&normed)?)?,
        };
        let ff = self.wo.forward(&activated)?;
        Ok(add(hidden, &ff)?)
    }

    fn quantize(&mut self, bits: i32, group_size: i32) -> Result<()> {
        for lin in std::iter::once(&mut self.wi0)
            .chain(self.wi1.iter_mut())
            .chain(std::iter::once(&mut self.wo))
        {
            if lin.fp8_base().is_none() && lin.convrot_base().is_none() {
                lin.quantize(bits, Some(group_size))?;
            }
        }
        Ok(())
    }

    fn push_quant_arrays(&self, out: &mut Vec<Array>) {
        for lin in std::iter::once(&self.wi0)
            .chain(self.wi1.iter())
            .chain(std::iter::once(&self.wo))
        {
            if let Some((wq, scales, biases, _, _, _)) = lin.quantized_params() {
                out.push(wq.clone());
                out.push(scales.clone());
                out.push(biases.clone());
            }
        }
    }
}

fn load_norm_weight(w: &Weights, key: &str, mode: T5NormMode) -> Result<Array> {
    let arr = w.require(key)?;
    match mode {
        T5NormMode::HandRolledF32KeepDtype => Ok(arr.clone()),
        T5NormMode::FastRmsNormF32 => Ok(arr.as_dtype(Dtype::Float32)?),
    }
}

fn apply_t5_norm(x: &Array, weight: &Array, eps: f32, mode: T5NormMode) -> Result<Array> {
    match mode {
        T5NormMode::HandRolledF32KeepDtype => {
            let var = power(x, Array::from_slice(&[2.0_f32], &[1]))?.mean_axis(-1, true)?;
            let normed = multiply(x, &add(&var, scalar(eps))?.rsqrt()?)?;
            Ok(multiply(weight, &normed)?)
        }
        T5NormMode::FastRmsNormF32 => Ok(rms_norm(x, weight, eps)?),
    }
}

/// `[B, L, heads·d_kv]` → `[B, heads, L, d_kv]`.
fn shape_t5(x: &Array, heads: i32, head_dim: Option<i32>) -> Result<Array> {
    let sh = x.shape();
    let b = sh[0];
    let s = sh[1];
    let d = head_dim.unwrap_or_else(|| sh[2] / heads);
    Ok(x.reshape(&[b, s, heads, d])?
        .transpose_axes(&[0, 2, 1, 3])?)
}

/// `[B, heads, L, d_kv]` → `[B, L, heads·d_kv]`.
fn unshape_t5(x: &Array) -> Result<Array> {
    let sh = x.shape();
    Ok(x.transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[sh[0], sh[2], sh[1] * sh[3]])?)
}

/// Bidirectional T5 relative-position bucket grid (`bucket[q * L + k] = bucket(k - q)`).
pub fn relative_position_buckets(seq_len: i32, num_buckets: i32, max_distance: f32) -> Vec<i32> {
    let mut buckets = Vec::with_capacity((seq_len * seq_len) as usize);
    for context in 0..seq_len {
        for memory in 0..seq_len {
            buckets.push(relative_position_bucket(
                memory - context,
                num_buckets,
                max_distance,
            ));
        }
    }
    buckets
}

/// Bidirectional T5 relative-position bucket index.
pub fn relative_position_bucket(
    relative_position: i32,
    num_buckets: i32,
    max_distance: f32,
) -> i32 {
    let half = num_buckets / 2;
    let mut bucket = 0;
    let mut n = relative_position;
    if n > 0 {
        bucket += half;
    }
    n = n.abs();
    let max_exact = half / 2;
    let val = if n < max_exact {
        n
    } else {
        let log_ratio = (n as f32 / max_exact as f32).ln() / (max_distance / max_exact as f32).ln();
        let large = max_exact + (log_ratio * (half - max_exact) as f32).floor() as i32;
        large.min(half - 1)
    };
    bucket + val
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn t5_relative_position_buckets_match_known_edges() {
        assert_eq!(relative_position_bucket(0, 32, 128.0), 0);
        assert_eq!(relative_position_bucket(1, 32, 128.0), 17);
        assert_eq!(relative_position_bucket(-1, 32, 128.0), 1);
        assert_eq!(relative_position_bucket(128, 32, 128.0), 31);
        assert_eq!(relative_position_bucket(-128, 32, 128.0), 15);
    }

    #[test]
    fn validate_t5_group_size_accepts_32_and_64_only() {
        assert!(validate_t5_group_size(32).is_ok());
        assert!(validate_t5_group_size(64).is_ok());
        assert!(validate_t5_group_size(128).is_err());
        assert!(validate_t5_group_size(16).is_err());
    }

    #[test]
    fn t5_config_presets_match_known_geometries() {
        let xxl = T5Config::t5_v1_1_xxl();
        assert_eq!(xxl.num_layers, 24);
        assert_eq!(xxl.num_heads, 64);
        assert_eq!(xxl.rel_pos_bias, RelPosBiasMode::SharedLayer0);
        assert_eq!(xxl.key_layout, T5KeyLayout::Hf);
        assert_eq!(xxl.norm_mode, T5NormMode::HandRolledF32KeepDtype);

        let flan = T5Config::flan_t5_base();
        assert_eq!(flan.num_layers, 12);
        assert_eq!(flan.num_heads, 12);

        let wan = T5Config::umt5_wan_mlx(24, 64, 64, 32);
        assert_eq!(wan.rel_pos_bias, RelPosBiasMode::PerLayer);
        assert_eq!(wan.key_layout, T5KeyLayout::WanMlx);
        assert_eq!(wan.norm_mode, T5NormMode::FastRmsNormF32);
        assert!(wan.embed_f32);
        assert!(wan.pos_bias_f32);
    }

    #[test]
    fn quantizing_after_the_encoder_stream_is_armed_is_refused() {
        let dir_tmp = tempfile::tempdir().unwrap();
        let stream = T5BlockStream::new(
            WeightsSource::Dir(dir_tmp.path().to_path_buf()),
            "",
            DEFAULT_GROUP_SIZE,
        )
        .expect("stream");
        assert_eq!(stream.n_blocks(), T5_BLOCKS);

        let mut encoder = T5TextEncoder {
            shared: TokenEmbedding::Dense(Array::from_slice(&[1.0f32], &[1, 1])),
            blocks: Vec::new(),
            final_ln_w: Array::from_slice(&[1.0f32], &[1]),
            cfg: T5Config::t5_v1_1_xxl(),
            block_stream: None,
        };
        let unarmed = encoder
            .quantize_with_group_size(8, DEFAULT_GROUP_SIZE)
            .err()
            .map(|e| e.to_string());
        assert!(
            !unarmed
                .as_deref()
                .is_some_and(|e| e.contains("after the encoder block stream is armed")),
            "an unarmed encoder must not hit the ordering guard, got: {unarmed:?}"
        );

        encoder.block_stream = Some(stream);
        assert!(encoder.is_streamable());
        assert_eq!(encoder.resident_block_count(), 0);
        let error = encoder
            .quantize_with_group_size(8, DEFAULT_GROUP_SIZE)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("after the encoder block stream is armed"),
            "the refusal must name the ordering, got: {error}"
        );
    }
}
