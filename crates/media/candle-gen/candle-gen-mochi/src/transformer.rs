//! Mochi 1 **AsymmDiT** denoiser — port of `MochiTransformer3DModel` + `MochiTransformerBlock` +
//! `MochiAttnProcessor2_0` (diffusers `transformer_mochi.py` / `attention_processor.py`).
//!
//! A dual-stream MMDiT: a **visual** stream (patch-embedded latent tokens, `inner_dim = 3072`) and a
//! **text** stream (caption-projected T5 tokens, `pooled_projection_dim = 1536`) that interact only
//! through a single **joint** attention per block. Each block:
//!
//!  1. modulates both streams with `MochiRMSNormZero` (weightless f32 RMS-norm → `(1 + scale)`);
//!  2. runs joint attention — visual `to_{q,k,v}` (3072→3072) and text `add_{q,k,v}_proj`
//!     (1536→3072), per-head `qk_norm` (weighted RMS) on q/k **and** the added q/k, learned 3-D RoPE on
//!     the **visual** q/k only, then one masked SDPA over the concatenated `[visual | text]` keys
//!     (padded text keys get additive `−inf`), split back to `to_out` (3072→3072) + `to_add_out`
//!     (3072→1536);
//!  3. applies **tanh-gated** dual residuals and a SwiGLU FFN per stream.
//!
//! The final block is `context_pre_only` — it drops the text-stream output path (no `to_add_out` /
//! `ff_context`, and `norm1_context` is a `MochiLayerNormContinuous` instead).
//!
//! **Dtype (parity regime):** weights are stored at the loaded dtype (bf16 in production), but the whole
//! forward runs **f32 activations** — the exact `mlx-gen-mochi` compute regime the parity tolerances were
//! calibrated against. The `nn::linear_*` helpers upcast each bf16 weight to f32 at the matmul (a
//! transient per-weight view), so f32 activations flow through bf16-stored projections; when the weight
//! is already f32 (the CPU synthetic path) it is a no-op.

use candle_gen::attention::{
    attend_nag, attention_budget_from_usize, AttentionPlan, AttnInputs, AttnMask, AttnPolicy,
};
use candle_gen::block_stack::{
    AtomicBlockStackDiagnostics, BlockGroupKind, BlockGroupLayout, BlockStackConfig,
    BlockStackDiagnostics, BlockStackLayout, CandleBlockStack, NoopBlockHooks,
};
use candle_gen::candle_core::{DType, Device, Tensor, D};
use candle_gen::candle_nn::VarBuilder;
use candle_gen::gen_core::attention::AttnScale;
use candle_gen::gen_core::nag::AttnNag;
use candle_gen::gen_core::safetensors_shards::{
    resolve_directory_safetensors_shards, resolve_indexed_safetensors_shards, snapshot_shard_roots,
};
use candle_gen::gen_core::{CancelFlag, NagConfig};
use candle_gen::quant::QLinear;
use candle_gen::{CandleError, Result};

use crate::nn::{linear_b, rms_weighted, silu, timestep_sincos};
use crate::rope::MochiRope;

static BLOCK_STACK_DIAGNOSTICS: AtomicBlockStackDiagnostics = AtomicBlockStackDiagnostics::new();

/// Reset the process-wide block-stack diagnostics for Mochi AsymmDiT (`SW-7441`).
pub fn reset_block_stack_diagnostics() {
    BLOCK_STACK_DIAGNOSTICS.reset();
}

/// Snapshot unified [`BlockStackDiagnostics`] since the last reset (`SW-7441`).
pub fn block_stack_diagnostics() -> BlockStackDiagnostics {
    BLOCK_STACK_DIAGNOSTICS.snapshot()
}

/// AsymmDiT geometry (`transformer/config.json`). `inner_dim = num_heads · head_dim = 3072`.
#[derive(Debug, Clone, Copy)]
pub struct MochiDitConfig {
    pub patch_size: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_layers: usize,
    pub pooled_dim: usize,
    pub in_channels: usize,
    pub text_embed_dim: usize,
    pub time_embed_dim: usize,
    /// Normalization epsilon for the block's weightless norms (`1e-6`).
    pub eps: f64,
}

impl Default for MochiDitConfig {
    fn default() -> Self {
        Self {
            patch_size: 2,
            num_heads: 24,
            head_dim: 128,
            num_layers: 48,
            pooled_dim: 1536,
            in_channels: 12,
            text_embed_dim: gen_core_family::mochi::TEXT_EMBED_DIM,
            time_embed_dim: 256,
            eps: 1e-6,
        }
    }
}

impl MochiDitConfig {
    /// `inner_dim = num_heads · head_dim`.
    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }

    /// Visual SwiGLU hidden width (`FeedForward(mult=4)` × swiglu `2/3`): `inner·4·2/3` (= 8192). The
    /// `ff.net.0.proj` maps `inner → 2·ff_inner`, `ff.net.2` maps `ff_inner → inner`. Matches the
    /// crate's own block-fixture arithmetic and the real snapshot shapes.
    pub fn ff_inner(&self) -> usize {
        (self.inner_dim() * 4 * 2) / 3
    }

    /// Text (`ff_context`) SwiGLU hidden width: `pooled·4·2/3` (= 4096).
    pub fn ff_ctx_inner(&self) -> usize {
        (self.pooled_dim * 4 * 2) / 3
    }
}

/// Per-head `qk_norm` epsilon (`MochiAttention(eps=1e-5)`), distinct from the block's `1e-6`.
const QK_NORM_EPS: f64 = 1e-5;

// ---------------------------------------------------------------------------- primitives

/// `emb.chunk(n, dim=-1)` — split a `[.., n·d]` modulation vector into `n` `[.., d]` parts.
fn chunk_last(x: &Tensor, n: usize) -> Result<Vec<Tensor>> {
    Ok(x.chunk(n, D::Minus1)?)
}

/// `(1 + scale)` broadcast over a length-1 sequence axis: `[B, d]` → `[B, 1, d]` (the pre-SW-6129
/// sites' factor; the tests' oracle).
#[cfg(test)]
fn scale_plus_one_seq(scale: &Tensor) -> Result<Tensor> {
    Ok(scale.affine(1.0, 1.0)?.unsqueeze(1)?)
}

/// `tanh(gate)` with a length-1 sequence axis inserted: `[B, d]` → `[B, 1, d]`.
fn tanh_gate_seq(gate: &Tensor) -> Result<Tensor> {
    Ok(gate.tanh()?.unsqueeze(1)?)
}

/// The f32 weightless RMS chain of [`crate::nn::rms_weightless`] (`x / sqrt(mean(x²) + eps)`, kept in f32).
fn rms_f32_chain(eps: f64) -> candle_gen::modulate::AdaLnChain<'static> {
    candle_gen::modulate::AdaLnChain::rms(eps).modulate_in(DType::F32)
}

/// `rms_weightless(x, eps) · (1 + scale)` (`scale` `[B, d]`) — the Mochi `MochiRMSNormZero` /
/// `MochiLayerNormContinuous` scale-only modulation — as the shared fused scale-only AdaLN over that
/// exact f32 chain (SW-6129): one launch on CUDA, the chain itself elsewhere.
fn rms_scale(x: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::modulate::adaln_chain_scale_only(
        x,
        &rms_f32_chain(eps),
        &scale.unsqueeze(1)?,
    )?)
}

/// `rms_weightless(x, eps) · tanh(gate)` (`gate` `[B, d]`) — the sandwich-norm gated residual — as
/// the shared fused scale-only AdaLN, direct-scale form, over the same exact f32 chain (SW-6129).
fn rms_gate(x: &Tensor, eps: f64, gate: &Tensor) -> Result<Tensor> {
    Ok(candle_gen::modulate::adaln_chain_scale_only(
        x,
        &rms_f32_chain(eps).direct_scale(),
        &tanh_gate_seq(gate)?,
    )?)
}

/// `layer_norm_no_affine(x, eps) · (1 + scale) + shift` (`[B, d]` rows) — the final
/// `AdaLayerNormContinuous` — as the shared fused AdaLN over that exact f32 chain (SW-6129).
fn layer_modulate(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    let spec = candle_gen::modulate::AdaLnChain::layer(eps).modulate_in(DType::F32);
    Ok(candle_gen::modulate::adaln_chain(
        x,
        &spec,
        &scale.unsqueeze(1)?,
        &shift.unsqueeze(1)?,
    )?)
}

// ---------------------------------------------------------------------------- SwiGLU FFN

/// SwiGLU feed-forward (`FeedForward(activation="swiglu", bias=False)`): `proj` (`d → 2·ff_inner`),
/// split into `(value, gate)`, `value · silu(gate)`, then `out` (`ff_inner → d`). Both projections are
/// [`MOCHI_QUANT_SUFFIXES`](../../mlx-gen/mlx-gen-mochi/src/convert.rs) targets, so each **packed-detects**
/// on its `.scales` sibling (a pre-quantized q4/q8 tier) via `QLinear::linear_detect`, else stays dense.
struct SwiGlu {
    proj: QLinear, // [2·ff_inner, d]
    out: QLinear,  // [d, ff_inner]
}

impl SwiGlu {
    /// `d` is the stream width (visual `inner`, text `pooled`); `ff_inner` the SwiGLU hidden width. The
    /// dense fallback shapes off `(d, ff_inner)`; the packed path ignores them (dims come from the pack).
    fn load(vb: &VarBuilder, d: usize, ff_inner: usize) -> Result<Self> {
        Ok(Self {
            proj: QLinear::linear_detect(d, 2 * ff_inner, vb, "net.0.proj", false)?,
            out: QLinear::linear_detect(ff_inner, d, vb, "net.2", false)?,
        })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // `forward_upcast`: the dense arm upcasts the bf16 weight to the f32 activation dtype per matmul
        // (byte-identical to the old `linear_nb`); the packed arm dequantizes to f32 and matmuls (sc-7702).
        let h = self.proj.forward_upcast(x)?;
        let parts = chunk_last(&h, 2)?;
        let gated = candle_gen::mlp::swiglu(&parts[1], &parts[0])?;
        Ok(self.out.forward_upcast(&gated)?)
    }
}

// ---------------------------------------------------------------------------- attention

/// Mochi joint attention (`MochiAttention` + `MochiAttnProcessor2_0`). The `to_q/k/v`, added
/// `add_{q,k,v}_proj`, `to_out.0`, and `to_add_out` projections are `MOCHI_QUANT_SUFFIXES` targets, so
/// each **packed-detects** on its `.scales` sibling (a pre-quantized q4/q8 tier) via
/// `QLinear::linear_detect`, else loads dense unchanged. The per-head `qk_norm` weights stay dense.
pub struct MochiAttention {
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    add_q: QLinear,
    add_k: QLinear,
    add_v: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    norm_added_q: Tensor,
    norm_added_k: Tensor,
    /// `to_out.0` (biased).
    to_out: QLinear,
    /// `to_add_out` (biased) — absent when `context_pre_only`.
    to_add_out: Option<QLinear>,
    num_heads: usize,
    head_dim: usize,
    attn_budget: usize,
}

impl MochiAttention {
    fn load(vb: &VarBuilder, cfg: &MochiDitConfig, context_pre_only: bool) -> Result<Self> {
        let inner = cfg.inner_dim();
        let pooled = cfg.pooled_dim;
        let g = |n: &str| vb.get_unchecked(n);
        let to_add_out = if context_pre_only {
            None
        } else {
            // to_add_out: [pooled, inner] — the visual→text output projection (biased).
            Some(QLinear::linear_detect(
                inner,
                pooled,
                vb,
                "to_add_out",
                true,
            )?)
        };
        Ok(Self {
            to_q: QLinear::linear_detect(inner, inner, vb, "to_q", false)?,
            to_k: QLinear::linear_detect(inner, inner, vb, "to_k", false)?,
            to_v: QLinear::linear_detect(inner, inner, vb, "to_v", false)?,
            // add_{q,k,v}_proj: [inner, pooled] — the text stream is projected pooled → inner.
            add_q: QLinear::linear_detect(pooled, inner, vb, "add_q_proj", false)?,
            add_k: QLinear::linear_detect(pooled, inner, vb, "add_k_proj", false)?,
            add_v: QLinear::linear_detect(pooled, inner, vb, "add_v_proj", false)?,
            norm_q: g("norm_q.weight")?,
            norm_k: g("norm_k.weight")?,
            norm_added_q: g("norm_added_q.weight")?,
            norm_added_k: g("norm_added_k.weight")?,
            to_out: QLinear::linear_detect(inner, inner, vb, "to_out.0", true)?,
            to_add_out,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
        })
    }

    pub fn set_attention_budget(&mut self, budget: usize) {
        self.attn_budget = budget.max(1);
    }

    /// Split `[B, S, inner]` → `[B, S, heads, head_dim]`.
    fn to_heads(&self, x: &Tensor) -> Result<Tensor> {
        Ok(candle_gen::qkv::split_heads(
            x,
            self.num_heads,
            self.head_dim,
        )?)
    }

    /// Joint attention. `visual [B, Sv, inner]`, `text [B, St, pooled]`, and `joint_mask` is the
    /// prebuilt additive mask `[B, 1, 1, Sv+St]` shared by every transformer block.
    /// Returns `(visual_out [B, Sv, inner], Some(text_out [B, St, pooled]))` (text `None` when
    /// `context_pre_only`). All-f32.
    pub fn forward(
        &self,
        visual: &Tensor,
        text: &Tensor,
        rope: &MochiRope,
        joint_mask: &Tensor,
    ) -> Result<(Tensor, Option<Tensor>)> {
        self.forward_guided(visual, text, rope, joint_mask, None)
    }

    /// [`Self::forward`] with an optional NAG declaration of the packed `[visual | text]` rows
    /// (`gen_core_family::mochi::mochi_nag_layout`: the text holds the positive caption followed by
    /// the negative one). With `nag` the joint call runs through the shared
    /// [`candle_gen::attention::attend_nag`]; without it the call is the unguided one, unchanged.
    pub fn forward_guided(
        &self,
        visual: &Tensor,
        text: &Tensor,
        rope: &MochiRope,
        joint_mask: &Tensor,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Tensor, Option<Tensor>)> {
        let sv = visual.dim(1)?;
        let st = text.dim(1)?;

        // Visual q/k/v (+ per-head qk_norm) with RoPE on q/k. `forward_upcast`: dense arm upcasts the
        // bf16 weight to the f32 activation dtype (== the old `linear_nb`); packed arm dequantizes to f32.
        let q = self.to_heads(&self.to_q.forward_upcast(visual)?)?;
        let k = self.to_heads(&self.to_k.forward_upcast(visual)?)?;
        let v = self.to_heads(&self.to_v.forward_upcast(visual)?)?;
        let q = rope.apply(&rms_weighted(&q, &self.norm_q, QK_NORM_EPS)?)?;
        let k = rope.apply(&rms_weighted(&k, &self.norm_k, QK_NORM_EPS)?)?;

        // Text q/k/v (+ per-head qk_norm), no RoPE.
        let eq = self.to_heads(&self.add_q.forward_upcast(text)?)?;
        let ek = self.to_heads(&self.add_k.forward_upcast(text)?)?;
        let ev = self.to_heads(&self.add_v.forward_upcast(text)?)?;
        let eq = rms_weighted(&eq, &self.norm_added_q, QK_NORM_EPS)?;
        let ek = rms_weighted(&ek, &self.norm_added_k, QK_NORM_EPS)?;
        // v/ev come from bf16-stored projections; upcast to f32 to match q/k (rms/rope already f32).
        let v = v.to_dtype(DType::F32)?;
        let ev = ev.to_dtype(DType::F32)?;

        // → [B, heads, S, head_dim]; concat visual + text along the sequence axis.
        let t = |a: &Tensor| -> Result<Tensor> { Ok(a.transpose(1, 2)?.contiguous()?) };
        let full_q = Tensor::cat(&[&t(&q)?, &t(&eq)?], 2)?.contiguous()?;
        let full_k = Tensor::cat(&[&t(&k)?, &t(&ek)?], 2)?.contiguous()?;
        let full_v = Tensor::cat(&[&t(&v)?, &t(&ev)?], 2)?.contiguous()?;

        let scale = 1.0f64 / (self.head_dim as f64).sqrt();
        let out = match nag {
            None => crate::nn::sdpa_with_budget(
                &full_q,
                &full_k,
                &full_v,
                scale,
                Some(joint_mask),
                self.attn_budget,
            )?,
            Some(nag) => attend_nag(
                "mochi",
                AttnInputs::new(&full_q, &full_k, &full_v)
                    .with_mask(AttnMask::Additive(joint_mask))
                    .with_nag(nag),
                AttnPolicy::dense()
                    .with_plan(AttentionPlan::budgeted(attention_budget_from_usize(
                        self.attn_budget,
                    )))
                    .with_scale(AttnScale::Explicit(scale as f32)),
            )?,
        };

        // → [B, Sv+St, inner]; split back to visual / text.
        let (b, _, _, _) = out.dims4()?;
        let inner = self.num_heads * self.head_dim;
        let out = out
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, sv + st, inner))?;
        let vis = out.narrow(1, 0, sv)?;
        let txt = out.narrow(1, sv, st)?;

        let hidden = self.to_out.forward_upcast(&vis)?;
        let enc = match &self.to_add_out {
            Some(l) => Some(l.forward_upcast(&txt)?),
            None => None,
        };
        Ok((hidden, enc))
    }
}

/// Build the additive joint attention mask `[B, 1, 1, num_visual + St]`: `0` for the visual keys and
/// valid text keys, `−inf` for padded text keys (`enc_mask == 0`). Broadcasts over query + heads.
fn build_joint_mask(enc_mask: &Tensor, num_visual: usize) -> Result<Tensor> {
    let (b, st) = enc_mask.dims2()?;
    let m = enc_mask.to_dtype(DType::F32)?.to_vec2::<f32>()?;
    let total = num_visual + st;
    let mut data = vec![0f32; b * total];
    for (bi, row) in m.iter().enumerate() {
        for (j, &mv) in row.iter().enumerate() {
            if mv == 0.0 {
                data[bi * total + num_visual + j] = f32::NEG_INFINITY;
            }
        }
    }
    Ok(Tensor::from_vec(data, (b, 1, 1, total), enc_mask.device())?)
}

// ---------------------------------------------------------------------------- block

/// `norm1_context` variant: a `MochiRMSNormZero` (non-final blocks) or a `MochiLayerNormContinuous`
/// (the final `context_pre_only` block).
enum NormContext {
    /// `MochiRMSNormZero`: `linear [4·pooled, inner]` → 4 modulation chunks.
    Zero { lin_w: Tensor, lin_b: Tensor },
    /// `MochiLayerNormContinuous`: `linear_1 [pooled, inner]` → a single scale.
    Continuous { lin_w: Tensor, lin_b: Tensor },
}

/// One `MochiTransformerBlock` — the dual-stream MMDiT block.
pub struct MochiTransformerBlock {
    norm1_w: Tensor, // [4·inner, inner]
    norm1_b: Tensor,
    norm1_context: NormContext,
    attn: MochiAttention,
    ff: SwiGlu,
    /// `None` on the final `context_pre_only` block — the text output path is dropped.
    ff_context: Option<SwiGlu>,
    eps: f64,
}

impl MochiTransformerBlock {
    /// Load block `vb` (e.g. `transformer_blocks.0`). `context_pre_only` (the final block) drops the
    /// text output path.
    pub fn load(vb: &VarBuilder, cfg: &MochiDitConfig, context_pre_only: bool) -> Result<Self> {
        let norm1_context = if context_pre_only {
            NormContext::Continuous {
                lin_w: vb.get_unchecked("norm1_context.linear_1.weight")?,
                lin_b: vb.get_unchecked("norm1_context.linear_1.bias")?,
            }
        } else {
            NormContext::Zero {
                lin_w: vb.get_unchecked("norm1_context.linear.weight")?,
                lin_b: vb.get_unchecked("norm1_context.linear.bias")?,
            }
        };
        let ff_context = if context_pre_only {
            None
        } else {
            Some(SwiGlu::load(
                &vb.pp("ff_context"),
                cfg.pooled_dim,
                cfg.ff_ctx_inner(),
            )?)
        };
        Ok(Self {
            norm1_w: vb.get_unchecked("norm1.linear.weight")?,
            norm1_b: vb.get_unchecked("norm1.linear.bias")?,
            norm1_context,
            attn: MochiAttention::load(&vb.pp("attn1"), cfg, context_pre_only)?,
            ff: SwiGlu::load(&vb.pp("ff"), cfg.inner_dim(), cfg.ff_inner())?,
            ff_context,
            eps: cfg.eps,
        })
    }

    pub fn set_attention_budget(&mut self, budget: usize) {
        self.attn.set_attention_budget(budget);
    }

    /// Forward the block. `hidden [B, Sv, inner]`, `enc [B, St, pooled]`, `temb [B, inner]`,
    /// `joint_mask [B, 1, 1, Sv+St]`. Returns the updated `(hidden, enc)`. All-f32.
    pub fn forward(
        &self,
        hidden: &Tensor,
        enc: &Tensor,
        temb: &Tensor,
        rope: &MochiRope,
        joint_mask: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_guided(hidden, enc, temb, rope, joint_mask, None)
    }

    /// [`Self::forward`] with an optional NAG declaration of the joint attention (see
    /// [`MochiAttention::forward_guided`]). Every text-stream op is token-wise, so under NAG `enc`
    /// carries the positive caption followed by the negative one and both share the block's
    /// modulation.
    pub fn forward_guided(
        &self,
        hidden: &Tensor,
        enc: &Tensor,
        temb: &Tensor,
        rope: &MochiRope,
        joint_mask: &Tensor,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let eps = self.eps;
        let silu_temb = silu(&temb.to_dtype(DType::F32)?)?;

        // norm1 (visual): (scale_msa, gate_msa, scale_mlp, gate_mlp).
        let emb = linear_b(&silu_temb, &self.norm1_w, &self.norm1_b)?;
        let c = chunk_last(&emb, 4)?;
        let (scale_msa, gate_msa, scale_mlp, gate_mlp) = (&c[0], &c[1], &c[2], &c[3]);
        let norm_h = rms_scale(hidden, eps, scale_msa)?;

        // norm1_context (text).
        let (norm_e, ctx_gates) = match &self.norm1_context {
            NormContext::Zero { lin_w, lin_b } => {
                let emb_c = linear_b(&silu_temb, lin_w, lin_b)?;
                let cc = chunk_last(&emb_c, 4)?;
                let norm_e = rms_scale(enc, eps, &cc[0])?;
                (norm_e, Some((cc[1].clone(), cc[2].clone(), cc[3].clone())))
            }
            NormContext::Continuous { lin_w, lin_b } => {
                let scale_c = linear_b(&silu_temb, lin_w, lin_b)?;
                let norm_e = rms_scale(enc, eps, &scale_c)?;
                (norm_e, None)
            }
        };

        // Joint attention.
        let (attn_h, attn_e) = self
            .attn
            .forward_guided(&norm_h, &norm_e, rope, joint_mask, nag)?;

        // Visual residuals: tanh-gated attn, SwiGLU FFN with (1+scale_mlp) mod, tanh-gated ff.
        let hidden = (hidden + rms_gate(&attn_h, eps, gate_msa)?)?;
        let norm_h2 = rms_scale(&hidden, eps, scale_mlp)?;
        let ff_out = self.ff.forward(&norm_h2)?;
        let hidden = (&hidden + rms_gate(&ff_out, eps, gate_mlp)?)?;

        // Text residuals (skipped on the final context_pre_only block).
        let enc = match (ctx_gates, attn_e, &self.ff_context) {
            (Some((e_gate_msa, e_scale_mlp, e_gate_mlp)), Some(attn_e), Some(ff_ctx)) => {
                let enc = (enc + rms_gate(&attn_e, eps, &e_gate_msa)?)?;
                let norm_e2 = rms_scale(&enc, eps, &e_scale_mlp)?;
                let ff_e = ff_ctx.forward(&norm_e2)?;
                (&enc + rms_gate(&ff_e, eps, &e_gate_mlp)?)?
            }
            _ => enc.clone(),
        };

        Ok((hidden, enc))
    }
}

// ---------------------------------------------------------------------- time embedding

/// `MochiAttentionPool` — a single learned query (the masked-mean "class" token) attends over the raw
/// T5 tokens to pool them into one `[B, output_dim]` conditioning vector.
struct AttentionPool {
    to_kv_w: Tensor,
    to_kv_b: Tensor,
    to_q_w: Tensor,
    to_q_b: Tensor,
    to_out_w: Tensor,
    to_out_b: Tensor,
    num_heads: usize,
    embed_dim: usize,
}

impl AttentionPool {
    fn load(vb: &VarBuilder, num_heads: usize) -> Result<Self> {
        let g = |n: &str| vb.get_unchecked(n);
        let to_kv_w = g("to_kv.weight")?;
        let embed_dim = to_kv_w.dim(1)?; // to_kv: [2·embed, embed]
        Ok(Self {
            to_kv_w,
            to_kv_b: g("to_kv.bias")?,
            to_q_w: g("to_q.weight")?,
            to_q_b: g("to_q.bias")?,
            to_out_w: g("to_out.weight")?,
            to_out_b: g("to_out.bias")?,
            num_heads,
            embed_dim,
        })
    }

    /// `x [B, L, D]` (f32), `mask [B, L]` (0/1 f32) → pooled `[B, output_dim]`.
    fn forward(&self, x: &Tensor, mask: &Tensor) -> Result<Tensor> {
        let (b, l, d) = x.dims3()?;
        let head_dim = self.embed_dim / self.num_heads;

        // pool_tokens: weighted mean over valid tokens → the query "class" token.
        let m = mask.to_dtype(DType::F32)?.reshape((b, l, 1))?;
        let denom = m.sum_keepdim(1)?.clamp(1.0, f64::INFINITY)?; // [B,1,1] clamp≥1
        let mnorm = m.broadcast_div(&denom)?;
        let x_pool = x.broadcast_mul(&mnorm)?.sum_keepdim(1)?; // [B, 1, D]

        // Concat pooled + tokens; KV over all, Q from the pooled token only.
        let xcat = Tensor::cat(&[&x_pool, x], 1)?; // [B, 1+L, D]
        let kv = linear_b(&xcat, &self.to_kv_w, &self.to_kv_b)?; // [B, 1+L, 2D]
        let q = linear_b(&x_pool.reshape((b, d))?, &self.to_q_w, &self.to_q_b)?; // [B, D]

        // Heads: kv [B, 1+L, 2, H, hd] → [B, H, 2, 1+L, hd] → k, v.
        let lk = l + 1;
        let kv = kv
            .reshape((b, lk, 2, self.num_heads, head_dim))?
            .permute((0, 3, 2, 1, 4))?
            .contiguous()?; // [B, H, 2, 1+L, hd]
        let k = kv.narrow(2, 0, 1)?.squeeze(2)?.contiguous()?; // [B, H, 1+L, hd]
        let v = kv.narrow(2, 1, 1)?.squeeze(2)?.contiguous()?;
        let q = q.reshape((b, self.num_heads, 1, head_dim))?; // [B, H, 1, hd]

        // Additive mask [B, 1, 1, 1+L]: key 0 (pooled) always valid; text keys 0/−inf per `mask`.
        let mvals = mask.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        let mut mdata = vec![0f32; b * lk];
        for (bi, row) in mvals.iter().enumerate() {
            for (j, &mv) in row.iter().enumerate() {
                if mv == 0.0 {
                    mdata[bi * lk + 1 + j] = f32::NEG_INFINITY;
                }
            }
        }
        let attn_mask = Tensor::from_vec(mdata, (b, 1, 1, lk), x.device())?;

        let scale = 1.0f64 / (head_dim as f64).sqrt();
        let out = crate::nn::sdpa(&q, &k, &v, scale, Some(&attn_mask))?; // [B,H,1,hd]
        let out = out.reshape((b, self.embed_dim))?; // squeeze(2).flatten(1,2)
        linear_b(&out, &self.to_out_w, &self.to_out_b)
    }
}

/// `MochiCombinedTimestepCaptionEmbedding` — sinusoidal-timestep MLP + masked attention-pool of the raw
/// T5 tokens (summed into `temb`), plus the `caption_proj` that projects the raw T5 tokens into the
/// 1536-dim text stream. Returns `(temb [B, inner], caption [B, L, pooled])`.
struct TimeEmbed {
    ts_lin1_w: Tensor,
    ts_lin1_b: Tensor,
    ts_lin2_w: Tensor,
    ts_lin2_b: Tensor,
    pooler: AttentionPool,
    caption_w: Tensor,
    caption_b: Tensor,
    time_embed_dim: usize,
}

impl TimeEmbed {
    fn load(vb: &VarBuilder, cfg: &MochiDitConfig) -> Result<Self> {
        let g = |n: &str| vb.get_unchecked(n);
        Ok(Self {
            ts_lin1_w: g("timestep_embedder.linear_1.weight")?,
            ts_lin1_b: g("timestep_embedder.linear_1.bias")?,
            ts_lin2_w: g("timestep_embedder.linear_2.weight")?,
            ts_lin2_b: g("timestep_embedder.linear_2.bias")?,
            // The reference builds the pooler with num_attention_heads=8.
            pooler: AttentionPool::load(&vb.pp("pooler"), 8)?,
            caption_w: g("caption_proj.weight")?,
            caption_b: g("caption_proj.bias")?,
            time_embed_dim: cfg.time_embed_dim,
        })
    }

    fn forward(
        &self,
        timestep: &Tensor,
        enc: &Tensor,
        enc_mask: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        // Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0.0) → [B, time_embed_dim] (f32).
        let time_proj = timestep_sincos(
            &timestep.to_dtype(DType::F32)?,
            self.time_embed_dim,
            10000.0,
            timestep.device(),
        )?;
        let te = linear_b(&time_proj, &self.ts_lin1_w, &self.ts_lin1_b)?;
        let te = silu(&te)?;
        let te = linear_b(&te, &self.ts_lin2_w, &self.ts_lin2_b)?; // [B, inner]

        let pooled = self.pooler.forward(enc, enc_mask)?; // [B, inner]
        let caption = self.caption(enc)?; // [B, L, pooled]
        let temb = (te + pooled)?;
        Ok((temb, caption))
    }

    /// `caption_proj`: raw T5 tokens `[B, L, text_embed]` → the text stream `[B, L, pooled]`.
    fn caption(&self, enc: &Tensor) -> Result<Tensor> {
        linear_b(enc, &self.caption_w, &self.caption_b)
    }
}

/// The negative caption of an active NAG request and its resolved controls, for
/// [`MochiTransformer3DModel::forward_guided`].
#[derive(Clone, Copy)]
pub struct MochiNagText<'a> {
    /// `[B, Ln, text_embed]` raw T5 last hidden state of the negative prompt.
    pub embeds: &'a Tensor,
    /// `[B, Ln]` 0/1 key mask of `embeds`.
    pub mask: &'a Tensor,
    /// The active NAG controls (`Capabilities::resolve_nag`).
    pub config: &'a NagConfig,
}

// ---------------------------------------------------------------------- full model

enum MochiBlocks {
    Resident(Vec<MochiTransformerBlock>),
    Streamed {
        vb: VarBuilder<'static>,
        window_size: Option<usize>,
    },
}

impl MochiBlocks {
    fn is_streamed(&self) -> bool {
        matches!(self, Self::Streamed { .. })
    }
}

/// The full Mochi 1 AsymmDiT — `MochiTransformer3DModel`. One `forward` = one CFG-branch velocity
/// prediction (call with the `[neg, pos]` batch for a full CFG step; combine downstream via
/// [`crate::scheduler::cfg_combine`]).
pub struct MochiTransformer3DModel {
    patch_w: Tensor, // torch [out, in, kh, kw]
    patch_b: Tensor,
    pos_frequencies: Tensor, // [3, heads, head_dim/2]
    time_embed: TimeEmbed,
    blocks: MochiBlocks,
    attn_budget: usize,
    norm_out_w: Tensor, // [2·inner, inner]
    norm_out_b: Tensor,
    proj_out_w: Tensor, // [patch²·out_ch, inner]
    proj_out_b: Tensor,
    cfg: MochiDitConfig,
    device: Device,
}

impl MochiTransformer3DModel {
    /// Build the full model from a VarBuilder rooted at the transformer root (`patch_embed.*`,
    /// `pos_frequencies`, `time_embed.*`, `transformer_blocks.*`, `norm_out.*`, `proj_out.*`).
    pub fn new(vb: VarBuilder, cfg: &MochiDitConfig, device: &Device) -> Result<Self> {
        let bvb = vb.pp("transformer_blocks");
        let blocks = (0..cfg.num_layers)
            .map(|i| MochiTransformerBlock::load(&bvb.pp(i), cfg, i == cfg.num_layers - 1))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_w: vb.get_unchecked("patch_embed.proj.weight")?,
            patch_b: vb.get_unchecked("patch_embed.proj.bias")?,
            pos_frequencies: vb.get_unchecked("pos_frequencies")?,
            time_embed: TimeEmbed::load(&vb.pp("time_embed"), cfg)?,
            blocks: MochiBlocks::Resident(blocks),
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
            norm_out_w: vb.get_unchecked("norm_out.linear.weight")?,
            norm_out_b: vb.get_unchecked("norm_out.linear.bias")?,
            proj_out_w: vb.get_unchecked("proj_out.weight")?,
            proj_out_b: vb.get_unchecked("proj_out.bias")?,
            cfg: *cfg,
            device: device.clone(),
        })
    }

    /// Build a block-streamed `MochiTransformer3DModel` whose `transformer_blocks.{i}` are loaded
    /// per window through [`CandleBlockStack`] (`SW-7441` rung 4).
    pub fn new_block_streamed(
        vb: VarBuilder<'static>,
        cfg: &MochiDitConfig,
        device: &Device,
    ) -> Result<Self> {
        Ok(Self {
            patch_w: vb.get_unchecked("patch_embed.proj.weight")?,
            patch_b: vb.get_unchecked("patch_embed.proj.bias")?,
            pos_frequencies: vb.get_unchecked("pos_frequencies")?,
            time_embed: TimeEmbed::load(&vb.pp("time_embed"), cfg)?,
            blocks: MochiBlocks::Streamed {
                vb: vb.clone(),
                window_size: None,
            },
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
            norm_out_w: vb.get_unchecked("norm_out.linear.weight")?,
            norm_out_b: vb.get_unchecked("norm_out.linear.bias")?,
            proj_out_w: vb.get_unchecked("proj_out.weight")?,
            proj_out_b: vb.get_unchecked("proj_out.bias")?,
            cfg: *cfg,
            device: device.clone(),
        })
    }

    /// Whether transformer blocks stream per window instead of staying resident.
    pub fn is_block_streamed(&self) -> bool {
        self.blocks.is_streamed()
    }

    /// Current attention score-element budget (rung 3).
    pub fn attention_budget(&self) -> usize {
        self.attn_budget
    }

    /// Set the attention score-element budget across resident blocks and future streamed blocks.
    pub fn set_attention_budget(&mut self, budget: usize) {
        self.attn_budget = budget.max(1);
        if let MochiBlocks::Resident(blocks) = &mut self.blocks {
            for block in blocks {
                block.set_attention_budget(self.attn_budget);
            }
        }
    }

    /// Set the bounded transformer-residency window size (rung 4).
    pub fn set_transformer_window(&mut self, window: usize) -> Result<()> {
        if window == 0 {
            return Err(CandleError::Msg(
                "mochi: transformer window size must be at least 1".into(),
            ));
        }
        match &mut self.blocks {
            MochiBlocks::Streamed { window_size, .. } => {
                *window_size = Some(window);
                Ok(())
            }
            MochiBlocks::Resident(_) => Err(CandleError::Unsupported(
                "mochi: transformer_window requires a block-streamed MochiTransformer3DModel"
                    .into(),
            )),
        }
    }

    /// Configured transformer block window size, if streamed.
    pub fn transformer_window(&self) -> Option<usize> {
        match &self.blocks {
            MochiBlocks::Streamed { window_size, .. } => *window_size,
            MochiBlocks::Resident(_) => None,
        }
    }

    /// Declarative [`BlockStackLayout`] for Mochi AsymmDiT.
    pub fn block_stack_layout_for(num_blocks: usize, streamable: bool) -> BlockStackLayout {
        BlockStackLayout::single_group(
            "mochi_1",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::DoubleStream,
                num_blocks,
            )
            .with_streamable(streamable),
        )
    }

    /// Declarative [`BlockStackLayout`] for this model instance.
    pub fn block_stack_layout(&self) -> BlockStackLayout {
        Self::block_stack_layout_for(self.cfg.num_layers, self.is_block_streamed())
    }

    /// Forward. `hidden [B, in_ch, F, H, W]` (latent), `enc [B, L, text_embed]` (raw T5), `timestep
    /// [B]`, `enc_mask [B, L]` (0/1). Returns the velocity `noise_pred [B, in_ch, F, H, W]` (f32).
    pub fn forward(
        &self,
        hidden: &Tensor,
        enc: &Tensor,
        timestep: &Tensor,
        enc_mask: &Tensor,
    ) -> Result<Tensor> {
        self.forward_cancellable(hidden, enc, timestep, enc_mask, &CancelFlag::new())
    }

    /// Cancellable forward driving both resident and streamed blocks through [`CandleBlockStack`].
    pub fn forward_cancellable(
        &self,
        hidden: &Tensor,
        enc: &Tensor,
        timestep: &Tensor,
        enc_mask: &Tensor,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        self.forward_guided(hidden, enc, timestep, enc_mask, None, cancel)
    }

    /// [`Self::forward_cancellable`] with an optional active NAG negative caption.
    ///
    /// With `nag`, `enc`/`enc_mask` are the positive caption only (one sample per latent, no CFG
    /// batch): the timestep embedding pools the positive caption, the text stream carries
    /// `[positive caption | negative caption]` on the token axis, and every joint attention runs the
    /// shared NAG op over `gen_core_family::mochi::mochi_nag_layout`, guiding only the video tokens.
    /// Without it the forward is the unguided one, unchanged.
    pub fn forward_guided(
        &self,
        hidden: &Tensor,
        enc: &Tensor,
        timestep: &Tensor,
        enc_mask: &Tensor,
        nag: Option<MochiNagText<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Tensor> {
        let (b, c, f, h, wd) = hidden.dims5()?;
        let p = self.cfg.patch_size;
        let ph = h / p;
        let pw = wd / p;
        let inner = self.cfg.inner_dim();

        candle_gen::execution::runtime(hidden.device(), DType::F32);
        // f32 activation stream (the parity regime).
        let hidden = hidden.to_dtype(DType::F32)?;
        let enc = enc.to_dtype(DType::F32)?;
        let enc_mask = enc_mask.to_dtype(DType::F32)?;

        // Time / caption embedding (raw T5 → temb + 1536-dim text stream).
        let (temb, enc_stream) = self.time_embed.forward(timestep, &enc, &enc_mask)?;
        // NAG: the negative caption joins the text stream after the positive one. The pooled
        // caption in `temb` is global conditioning and stays positive-only.
        let (enc_stream, enc_mask, nag_layout) = match &nag {
            None => (enc_stream, enc_mask, None),
            Some(negative) => {
                let neg_mask = negative.mask.to_dtype(DType::F32)?;
                let neg_stream = self
                    .time_embed
                    .caption(&negative.embeds.to_dtype(DType::F32)?)?;
                if neg_stream.dim(0)? != b || neg_mask.dims2()? != (b, neg_stream.dim(1)?) {
                    return Err(CandleError::Msg(format!(
                        "mochi NAG: negative caption {:?} / mask {:?} does not match batch {b}",
                        neg_stream.dims(),
                        neg_mask.dims()
                    )));
                }
                let layout = gen_core_family::mochi::mochi_nag_layout(
                    f * ph * pw,
                    enc_stream.dim(1)?,
                    neg_stream.dim(1)?,
                )?;
                (
                    Tensor::cat(&[&enc_stream, &neg_stream], 1)?,
                    Tensor::cat(&[&enc_mask, &neg_mask], 1)?,
                    Some(layout),
                )
            }
        };
        let guidance = nag
            .as_ref()
            .zip(nag_layout.as_ref())
            .map(|(negative, layout)| AttnNag {
                layout,
                config: negative.config,
            });
        #[cfg(test)]
        forward_log::record(forward_log::ForwardRecord {
            batch: b,
            text_rows: enc_stream.dim(1)?,
            nag: guidance.is_some(),
        });

        // Patchify (channels-first, candle-native NCHW conv2d): [B,C,F,H,W] → [B·F, C, H, W] →
        // Conv2d(patch, stride p) → [B·F, inner, ph, pw] → [B, F·ph·pw, inner].
        let x = hidden
            .permute((0, 2, 1, 3, 4))? // [B, F, C, H, W]
            .reshape((b * f, c, h, wd))?
            .contiguous()?;
        let pw_f32 = self.patch_w.to_dtype(DType::F32)?;
        let pb_f32 = self.patch_b.to_dtype(DType::F32)?;
        let x = __model_proof_output!(x.conv2d(&pw_f32, 0, p, 1, 1))?; // [B·F, inner, ph, pw]
        let x = __model_proof_output!(x.broadcast_add(&pb_f32.reshape((1, inner, 1, 1))?))?;
        let hs = x
            .reshape((b * f, inner, ph * pw))?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((b, f * ph * pw, inner))?;

        // Learned 3-D RoPE over the post-patch grid.
        let rope = MochiRope::new(&self.pos_frequencies, f, ph, pw, &self.device)?;
        // Geometry and text validity are constant across all blocks, so the host read and device
        // upload happen once per transformer forward.
        let joint_mask = build_joint_mask(&enc_mask, hs.dim(1)?)?;

        let stack = CandleBlockStack::new(self.block_stack_layout())?;
        let stack_config = BlockStackConfig::resident_default();
        let (hs, _enc_stream) = match &self.blocks {
            MochiBlocks::Resident(blocks) => {
                let mut hooks =
                    candle_gen::step_cache::StepCachePairFirstBlockHooks::new(NoopBlockHooks);
                let (out, diag) = stack.run_resident(
                    0,
                    blocks,
                    &stack_config,
                    cancel,
                    (hs, enc_stream),
                    &mut hooks,
                    |block, (h_in, e_in), _kv, _ctx| {
                        block.forward_guided(&h_in, &e_in, &temb, &rope, &joint_mask, guidance)
                    },
                )?;
                BLOCK_STACK_DIAGNOSTICS.record(&diag);
                out
            }
            MochiBlocks::Streamed { vb, window_size } => {
                let window = window_size.unwrap_or(self.cfg.num_layers).max(1);
                let streamed_cfg = stack_config
                    .with_window(Some(window))
                    .with_cancel_per_block(true);
                let last_layer = self.cfg.num_layers.saturating_sub(1);
                let cfg = self.cfg;
                let attn_budget = self.attn_budget;
                let mut hooks =
                    candle_gen::step_cache::StepCachePairFirstBlockHooks::new(NoopBlockHooks);
                let (out, diag) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &streamed_cfg,
                    cancel,
                    (hs, enc_stream),
                    &mut hooks,
                    || Ok(vb.pp("transformer_blocks")),
                    |view, index| {
                        let mut block = MochiTransformerBlock::load(
                            &view.pp(index),
                            &cfg,
                            index == last_layer,
                        )?;
                        block.set_attention_budget(attn_budget);
                        Ok(block)
                    },
                    |block, (h_in, e_in), _kv, _ctx| {
                        block.forward_guided(&h_in, &e_in, &temb, &rope, &joint_mask, guidance)
                    },
                )?;
                BLOCK_STACK_DIAGNOSTICS.record(&diag);
                out
            }
        };

        // AdaLayerNormContinuous (layer_norm, no affine) → proj_out.
        let emb = linear_b(&silu(&temb)?, &self.norm_out_w, &self.norm_out_b)?;
        let so = chunk_last(&emb, 2)?;
        let (scale, shift) = (&so[0], &so[1]);
        let hs = layer_modulate(&hs, 1e-6, scale, shift)?;
        let hs = linear_b(&hs, &self.proj_out_w, &self.proj_out_b)?; // [B, seq, p²·out_ch]

        // Unpatchify: [B, F, ph, pw, p, p, out_ch] → [B, out_ch, F, H, W].
        let out_ch = c; // out_channels == in_channels
        let hs = hs
            .reshape(vec![b, f, ph, pw, p, p, out_ch])?
            .permute([0usize, 6, 1, 2, 4, 3, 5])?
            .contiguous()?
            .reshape((b, out_ch, f, ph * p, pw * p))?;
        Ok(hs)
    }
}

/// Test-only record of every transformer forward: its batch, the joint text-stream rows it carried
/// and whether NAG guided it (SW-7522: an active NAG denoise is one batch-1 guided forward per step
/// and no CFG forward).
#[cfg(test)]
pub(crate) mod forward_log {
    use std::cell::RefCell;

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(crate) struct ForwardRecord {
        pub(crate) batch: usize,
        pub(crate) text_rows: usize,
        pub(crate) nag: bool,
    }

    thread_local! {
        static LOG: RefCell<Vec<ForwardRecord>> = const { RefCell::new(Vec::new()) };
    }

    pub(crate) fn record(record: ForwardRecord) {
        LOG.with(|log| log.borrow_mut().push(record));
    }

    /// The records of this thread since the last `take`.
    pub(crate) fn take() -> Vec<ForwardRecord> {
        LOG.with(|log| std::mem::take(&mut *log.borrow_mut()))
    }
}

/// Load the AsymmDiT transformer VarBuilder from `<root>/transformer/` — the **bf16** variant shards
/// referenced by `diffusion_pytorch_model.safetensors.index.bf16.json` (index-filtered so the overlapping
/// shard sets don't collide, like the T5 loader), at `dtype`.
pub fn load_transformer_var_builder(
    root: &std::path::Path,
    dtype: DType,
    device: &Device,
) -> Result<VarBuilder<'static>> {
    let dir = root.join("transformer");
    let roots = snapshot_shard_roots(&dir).map_err(|e| CandleError::Msg(e.to_string()))?;
    let files = if let Some(files) = resolve_indexed_safetensors_shards(
        &dir,
        "diffusion_pytorch_model.safetensors.index.bf16.json",
        &roots,
    )
    .map_err(|e| CandleError::Msg(e.to_string()))?
    {
        files
    } else if let Some(files) = resolve_indexed_safetensors_shards(
        &dir,
        "diffusion_pytorch_model.safetensors.index.json",
        &roots,
    )
    .map_err(|e| CandleError::Msg(e.to_string()))?
    {
        files
    } else {
        resolve_directory_safetensors_shards(&dir, &roots)
            .map_err(|e| CandleError::Msg(format!("mochi dit: {e}")))?
    };
    let files: Vec<_> = files.into_iter().map(|path| path.canonical_path).collect();
    let (_receipt, vb) = candle_gen::weight_plan::execute_candle_weight_lifecycle_for_paths(
        &crate::weight_plan::transformer_load_plan(),
        "transformer",
        &dir,
        &files,
        None,
        None,
        &candle_gen::gen_core::CancelFlag::new(),
        &mut candle_gen::gen_core::weight_plan::NoopLifecycleHooks,
        |_compiled| candle_gen::mmap_var_builder(&files, dtype, device),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |_compiled, v| Ok(v),
        |v, receipt| Ok((receipt, v)),
    )?;
    Ok(vb)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;
    use std::collections::HashMap;

    fn shard(path: &std::path::Path, key: &str, value: f32) {
        let header = format!(r#"{{"{key}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn indexed_transformer_preflights_only_bf16_index_shards_when_overlapping_sets_coexist() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join("transformer");
        std::fs::create_dir(&dir).unwrap();
        // Overlapping shard sets (real Mochi transformer ships both *-of-00003.bf16 and *-of-00005
        // with identical tensor keys).
        shard(
            &dir.join("diffusion_pytorch_model-00001-of-00005.safetensors"),
            "patch_embed.proj.weight",
            9.0,
        );
        shard(
            &dir.join("diffusion_pytorch_model-00001-of-00003.bf16.safetensors"),
            "patch_embed.proj.weight",
            3.0,
        );
        std::fs::write(
            dir.join("diffusion_pytorch_model.safetensors.index.bf16.json"),
            r#"{"weight_map":{"patch_embed.proj.weight":"diffusion_pytorch_model-00001-of-00003.bf16.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("diffusion_pytorch_model.safetensors.index.json"),
            r#"{"weight_map":{"patch_embed.proj.weight":"diffusion_pytorch_model-00001-of-00005.safetensors"}}"#,
        )
        .unwrap();

        let vb = load_transformer_var_builder(root, DType::F32, &Device::Cpu)
            .expect("indexed transformer loader must preflight only the bf16 index shards");
        assert_eq!(
            vb.get((1,), "patch_embed.proj.weight")
                .unwrap()
                .to_vec1::<f32>()
                .unwrap(),
            vec![3.0]
        );
    }

    #[test]
    fn indexed_transformer_loader_confines_bf16_and_standard_shards() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join("transformer");
        std::fs::create_dir(&dir).unwrap();
        shard(&dir.join("a.safetensors"), "a", 1.0);
        std::fs::create_dir(dir.join("nested")).unwrap();
        shard(&dir.join("nested/b.bin"), "b", 2.0);
        let bf16 = dir.join("diffusion_pytorch_model.safetensors.index.bf16.json");
        let standard = dir.join("diffusion_pytorch_model.safetensors.index.json");
        std::fs::write(
            &bf16,
            r#"{"weight_map":{"a":"a.safetensors","b":"nested/b.bin","c":"a.safetensors"}}"#,
        )
        .unwrap();
        std::fs::write(
            &standard,
            r#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        )
        .unwrap();
        let vb = load_transformer_var_builder(root, DType::F32, &Device::Cpu).unwrap();
        assert_eq!(
            vb.get((1,), "a").unwrap().to_vec1::<f32>().unwrap(),
            vec![1.0]
        );
        assert_eq!(
            vb.get((1,), "b").unwrap().to_vec1::<f32>().unwrap(),
            vec![2.0]
        );

        for name in [
            "../outside.safetensors",
            "/tmp/outside.safetensors",
            "missing.safetensors",
        ] {
            std::fs::write(
                &bf16,
                serde_json::json!({"weight_map":{"a":"a.safetensors","b":name}}).to_string(),
            )
            .unwrap();
            assert!(
                load_transformer_var_builder(root, DType::F32, &Device::Cpu).is_err(),
                "{name}"
            );
        }
        std::fs::remove_file(&bf16).unwrap();
        std::fs::write(&standard, r#"{"weight_map":{"a":"a.safetensors"}}"#).unwrap();
        assert!(load_transformer_var_builder(root, DType::F32, &Device::Cpu).is_ok());
        std::fs::write(
            &standard,
            r#"{"weight_map":{"a":"../outside.safetensors"}}"#,
        )
        .unwrap();
        assert!(load_transformer_var_builder(root, DType::F32, &Device::Cpu).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = root.join("outside.safetensors");
            shard(&outside, "b", 3.0);
            symlink(&outside, dir.join("external.safetensors")).unwrap();
            std::fs::write(&standard, r#"{"weight_map":{"a":"external.safetensors"}}"#).unwrap();
            assert!(load_transformer_var_builder(root, DType::F32, &Device::Cpu)
                .err()
                .unwrap()
                .to_string()
                .contains("outside authorized"));
            let fifo = dir.join("pipe.safetensors");
            assert!(std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success());
            std::fs::write(&standard, r#"{"weight_map":{"a":"pipe.safetensors"}}"#).unwrap();
            assert!(load_transformer_var_builder(root, DType::F32, &Device::Cpu)
                .err()
                .unwrap()
                .to_string()
                .contains("not a regular file"));
            std::fs::remove_file(&fifo).unwrap();

            let repository = root.join("models--org--mochi-dit");
            let cache_root = repository.join("snapshots/revision");
            let cache_dir = cache_root.join("transformer");
            let blobs = repository.join("blobs");
            std::fs::create_dir_all(&cache_dir).unwrap();
            std::fs::create_dir(&blobs).unwrap();
            shard(&blobs.join("digest"), "a", 4.0);
            symlink("../../../blobs/digest", cache_dir.join("a.safetensors")).unwrap();
            std::fs::write(
                cache_dir.join("diffusion_pytorch_model.safetensors.index.bf16.json"),
                r#"{"weight_map":{"a":"a.safetensors"}}"#,
            )
            .unwrap();
            let vb = load_transformer_var_builder(&cache_root, DType::F32, &Device::Cpu).unwrap();
            assert_eq!(
                vb.get((1,), "a").unwrap().to_vec1::<f32>().unwrap(),
                vec![4.0]
            );

            std::fs::remove_file(&standard).unwrap();
            std::fs::remove_file(dir.join("external.safetensors")).unwrap();
            let fallback = load_transformer_var_builder(root, DType::F32, &Device::Cpu).unwrap();
            assert_eq!(
                fallback.get((1,), "a").unwrap().to_vec1::<f32>().unwrap(),
                vec![1.0]
            );
            assert!(std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success());
            assert!(
                load_transformer_var_builder(root, DType::F32, &Device::Cpu).is_err(),
                "fallback must reject FIFO before mmap"
            );
        }
    }

    /// Deterministic small "random" fill, bounded so the block stays well-conditioned.
    fn rnd(shape: &[usize], seed: u64, dev: &Device) -> Tensor {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                (((i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed)) as f32 * 1e-6).sin()
                    * 0.05
            })
            .collect();
        Tensor::from_vec(data, shape, dev).unwrap()
    }

    /// A tiny full-model config: 2 heads × 8 head-dim → inner 16, pooled 8, 4 latent channels, 2 layers
    /// (block 0 normal, block 1 `context_pre_only`).
    fn tiny_full_cfg() -> MochiDitConfig {
        MochiDitConfig {
            patch_size: 2,
            num_heads: 2,
            head_dim: 8,
            num_layers: 2,
            pooled_dim: 8,
            in_channels: 4,
            text_embed_dim: 16,
            time_embed_dim: 8,
            eps: 1e-6,
        }
    }

    fn insert_block(
        w: &mut HashMap<String, Tensor>,
        cfg: &MochiDitConfig,
        prefix: &str,
        dev: &Device,
    ) {
        let inner = cfg.inner_dim();
        let pooled = cfg.pooled_dim;
        let hd = cfg.head_dim;
        let ff_inner = (4 * cfg.inner_dim() * 2) / 3;
        let ff_ctx_inner = (4 * cfg.pooled_dim * 2) / 3;
        let p = |s: &str| format!("{prefix}.{s}");
        let mut put = |k: String, t: Tensor| {
            w.insert(k, t);
        };
        put(p("norm1.linear.weight"), rnd(&[4 * inner, inner], 1, dev));
        put(p("norm1.linear.bias"), rnd(&[4 * inner], 2, dev));
        put(
            p("norm1_context.linear.weight"),
            rnd(&[4 * pooled, inner], 3, dev),
        );
        put(p("norm1_context.linear.bias"), rnd(&[4 * pooled], 4, dev));
        put(p("attn1.to_q.weight"), rnd(&[inner, inner], 5, dev));
        put(p("attn1.to_k.weight"), rnd(&[inner, inner], 6, dev));
        put(p("attn1.to_v.weight"), rnd(&[inner, inner], 7, dev));
        put(p("attn1.add_q_proj.weight"), rnd(&[inner, pooled], 8, dev));
        put(p("attn1.add_k_proj.weight"), rnd(&[inner, pooled], 9, dev));
        put(p("attn1.add_v_proj.weight"), rnd(&[inner, pooled], 10, dev));
        put(p("attn1.norm_q.weight"), rnd(&[hd], 11, dev));
        put(p("attn1.norm_k.weight"), rnd(&[hd], 12, dev));
        put(p("attn1.norm_added_q.weight"), rnd(&[hd], 13, dev));
        put(p("attn1.norm_added_k.weight"), rnd(&[hd], 14, dev));
        put(p("attn1.to_out.0.weight"), rnd(&[inner, inner], 15, dev));
        put(p("attn1.to_out.0.bias"), rnd(&[inner], 16, dev));
        put(p("attn1.to_add_out.weight"), rnd(&[pooled, inner], 17, dev));
        put(p("attn1.to_add_out.bias"), rnd(&[pooled], 18, dev));
        put(
            p("ff.net.0.proj.weight"),
            rnd(&[2 * ff_inner, inner], 19, dev),
        );
        put(p("ff.net.2.weight"), rnd(&[inner, ff_inner], 20, dev));
        put(
            p("ff_context.net.0.proj.weight"),
            rnd(&[2 * ff_ctx_inner, pooled], 21, dev),
        );
        put(
            p("ff_context.net.2.weight"),
            rnd(&[pooled, ff_ctx_inner], 22, dev),
        );
    }

    fn tiny_full_weights(cfg: &MochiDitConfig, dev: &Device) -> HashMap<String, Tensor> {
        let inner = cfg.inner_dim();
        let pooled = cfg.pooled_dim;
        let te = cfg.text_embed_dim;
        let ted = cfg.time_embed_dim;
        let in_ch = cfg.in_channels;
        let half = cfg.head_dim / 2;
        let out_dims = cfg.patch_size * cfg.patch_size * cfg.in_channels;

        let mut w = HashMap::new();
        w.insert(
            "patch_embed.proj.weight".into(),
            rnd(&[inner, in_ch, 2, 2], 200, dev),
        );
        w.insert("patch_embed.proj.bias".into(), rnd(&[inner], 201, dev));
        w.insert(
            "pos_frequencies".into(),
            rnd(&[3, cfg.num_heads, half], 202, dev),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_1.weight".into(),
            rnd(&[inner, ted], 203, dev),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_1.bias".into(),
            rnd(&[inner], 204, dev),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_2.weight".into(),
            rnd(&[inner, inner], 205, dev),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_2.bias".into(),
            rnd(&[inner], 206, dev),
        );
        w.insert(
            "time_embed.pooler.to_kv.weight".into(),
            rnd(&[2 * te, te], 207, dev),
        );
        w.insert(
            "time_embed.pooler.to_kv.bias".into(),
            rnd(&[2 * te], 208, dev),
        );
        w.insert(
            "time_embed.pooler.to_q.weight".into(),
            rnd(&[te, te], 209, dev),
        );
        w.insert("time_embed.pooler.to_q.bias".into(), rnd(&[te], 210, dev));
        w.insert(
            "time_embed.pooler.to_out.weight".into(),
            rnd(&[inner, te], 211, dev),
        );
        w.insert(
            "time_embed.pooler.to_out.bias".into(),
            rnd(&[inner], 212, dev),
        );
        w.insert(
            "time_embed.caption_proj.weight".into(),
            rnd(&[pooled, te], 213, dev),
        );
        w.insert(
            "time_embed.caption_proj.bias".into(),
            rnd(&[pooled], 214, dev),
        );
        w.insert(
            "norm_out.linear.weight".into(),
            rnd(&[2 * inner, inner], 215, dev),
        );
        w.insert("norm_out.linear.bias".into(), rnd(&[2 * inner], 216, dev));
        w.insert("proj_out.weight".into(), rnd(&[out_dims, inner], 217, dev));
        w.insert("proj_out.bias".into(), rnd(&[out_dims], 218, dev));

        insert_block(&mut w, cfg, "transformer_blocks.0", dev);
        insert_block(&mut w, cfg, "transformer_blocks.1", dev);
        // Block 1 is the final context_pre_only block → needs norm1_context.linear_1.
        w.insert(
            "transformer_blocks.1.norm1_context.linear_1.weight".into(),
            rnd(&[pooled, inner], 219, dev),
        );
        w.insert(
            "transformer_blocks.1.norm1_context.linear_1.bias".into(),
            rnd(&[pooled], 220, dev),
        );
        w
    }

    /// A single joint-attention block forwards to the right shapes and is deterministic — the CPU
    /// CI-green DiT-block gate (no model weights).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn block_forward_shapes_and_determinism() {
        let dev = Device::Cpu;
        let cfg = MochiDitConfig {
            num_layers: 1,
            ..tiny_full_cfg()
        };
        let mut wmap = HashMap::new();
        insert_block(&mut wmap, &cfg, "transformer_blocks.0", &dev);
        let vb = VarBuilder::from_tensors(wmap, DType::F32, &dev);
        let block =
            MochiTransformerBlock::load(&vb.pp("transformer_blocks").pp(0), &cfg, false).unwrap();

        // 1 frame × 2 × 2 = 4 visual tokens, 3 text tokens (2 valid, 1 pad), inner 16, pooled 8.
        let hidden = rnd(&[1, 4, 16], 100, &dev);
        let enc = rnd(&[1, 3, 8], 101, &dev);
        let temb = rnd(&[1, 16], 102, &dev);
        let enc_mask = Tensor::from_vec(vec![1.0f32, 1.0, 0.0], (1, 3), &dev).unwrap();
        let joint_mask = build_joint_mask(&enc_mask, 4).unwrap();
        let pf = rnd(&[3, 2, 4], 103, &dev);
        let rope = MochiRope::new(&pf, 1, 2, 2, &dev).unwrap();

        let (h1, e1) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        assert_eq!(h1.dims(), &[1, 4, 16]);
        assert_eq!(e1.dims(), &[1, 3, 8]);

        let (h2, e2) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        let close = |a: &Tensor, b: &Tensor| {
            (a - b)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
                < 1e-6
        };
        assert!(close(&h1, &h2) && close(&e1, &e2));
        assert!(h1
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|x| x.is_finite()));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::block_forward_shapes_and_determinism");
    }

    /// The full model forwards a `[neg, pos]` batch to a velocity of the latent shape, is
    /// deterministic, and finite — the CPU CI-green full-DiT gate (no model weights).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn full_model_forward_shapes_and_determinism() {
        let dev = Device::Cpu;
        let cfg = tiny_full_cfg();
        let vb = VarBuilder::from_tensors(tiny_full_weights(&cfg, &dev), DType::F32, &dev);
        let model = MochiTransformer3DModel::new(vb, &cfg, &dev).unwrap();

        // [B=2, C=4, F=1, H=4, W=4] latent, 3 text tokens (2 valid), timestep per batch element.
        let hidden = rnd(&[2, 4, 1, 4, 4], 300, &dev);
        let enc = rnd(&[2, 3, 16], 301, &dev);
        let timestep = Tensor::from_vec(vec![0.0f32, 25.0], 2, &dev).unwrap();
        let enc_mask =
            Tensor::from_vec(vec![1.0f32, 1.0, 0.0, 1.0, 0.0, 0.0], (2, 3), &dev).unwrap();

        let out = model.forward(&hidden, &enc, &timestep, &enc_mask).unwrap();
        assert_eq!(
            out.dims(),
            &[2, 4, 1, 4, 4],
            "noise_pred matches latent shape"
        );
        assert!(out
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
            .iter()
            .all(|x| x.is_finite()));

        let out2 = model.forward(&hidden, &enc, &timestep, &enc_mask).unwrap();
        let d = (&out - &out2)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(d, 0.0, "forward is deterministic");

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::full_model_forward_shapes_and_determinism");
    }

    /// The final `context_pre_only` block returns `enc` unchanged (the text output path is dropped).
    #[test]
    #[ignore = "model inference; explicit model workflow only"]
    fn context_pre_only_block_returns_enc_unchanged() {
        let dev = Device::Cpu;
        let cfg = MochiDitConfig {
            num_layers: 1,
            ..tiny_full_cfg()
        };
        let mut wmap = HashMap::new();
        insert_block(&mut wmap, &cfg, "transformer_blocks.0", &dev);
        // Final block: continuous norm1_context; the Zero linear + text-only weights are ignored.
        wmap.insert(
            "transformer_blocks.0.norm1_context.linear_1.weight".into(),
            rnd(&[cfg.pooled_dim, cfg.inner_dim()], 30, &dev),
        );
        wmap.insert(
            "transformer_blocks.0.norm1_context.linear_1.bias".into(),
            rnd(&[cfg.pooled_dim], 31, &dev),
        );
        let vb = VarBuilder::from_tensors(wmap, DType::F32, &dev);
        let block =
            MochiTransformerBlock::load(&vb.pp("transformer_blocks").pp(0), &cfg, true).unwrap();

        let hidden = rnd(&[1, 4, 16], 100, &dev);
        let enc = rnd(&[1, 3, 8], 101, &dev);
        let temb = rnd(&[1, 16], 102, &dev);
        let enc_mask = Tensor::from_vec(vec![1.0f32, 1.0, 0.0], (1, 3), &dev).unwrap();
        let joint_mask = build_joint_mask(&enc_mask, 4).unwrap();
        let pf = rnd(&[3, 2, 4], 103, &dev);
        let rope = MochiRope::new(&pf, 1, 2, 2, &dev).unwrap();
        let (h, e) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        assert_eq!(h.dims(), &[1, 4, 16]);
        // enc is bit-identical to the input (no context update on the final block).
        let same = (&e - &enc)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(same, 0.0);

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::context_pre_only_block_returns_enc_unchanged");
    }

    /// Tiny synthetic resident-vs-optimized parity proof (`SW-7441` AC2): compares resident
    /// unbounded AsymmDiT against block-streamed (`CandleBlockStack`, window=1) + chunked
    /// attention (`attn_budget = 16`) and verifies exact block-stack diagnostics and numerical
    /// parity.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_s_d_a_t_parity() {
        let dev = Device::Cpu;
        let cfg = tiny_full_cfg();
        let weights = tiny_full_weights(&cfg, &dev);

        let vb_res = VarBuilder::from_tensors(weights.clone(), DType::F32, &dev);
        let resident = MochiTransformer3DModel::new(vb_res, &cfg, &dev).unwrap();
        assert!(!resident.is_block_streamed());

        let vb_opt = VarBuilder::from_tensors(weights, DType::F32, &dev);
        let mut optimized =
            MochiTransformer3DModel::new_block_streamed(vb_opt, &cfg, &dev).unwrap();
        assert!(optimized.is_block_streamed());
        optimized.set_transformer_window(1).unwrap();
        optimized.set_attention_budget(16);

        let hidden = rnd(&[2, 4, 1, 4, 4], 300, &dev);
        let enc = rnd(&[2, 3, 16], 301, &dev);
        let timestep = Tensor::from_vec(vec![0.0f32, 25.0], 2, &dev).unwrap();
        let enc_mask =
            Tensor::from_vec(vec![1.0f32, 1.0, 0.0, 1.0, 0.0, 0.0], (2, 3), &dev).unwrap();

        let out_res = resident
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        reset_block_stack_diagnostics();
        let out_opt = optimized
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        let diag = block_stack_diagnostics();
        assert_eq!(diag.windows_opened, cfg.num_layers as u64);
        assert_eq!(diag.blocks_materialized, cfg.num_layers as u64);

        let max_diff = (&out_res - &out_opt)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            max_diff < 1e-5,
            "resident vs S+D+A+T optimized Mochi DiT max_diff={max_diff:.3e}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_s_d_a_t_parity");
    }

    fn nag_config() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    fn max_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    /// SW-7522 proof: under NAG one AsymmDiT block carries `[positive | negative]` captions through
    /// its text stream and guides only the video rows. Each caption row is its own branch's plain
    /// block result (positive caption: the NAG-off block; negative caption: the block run with the
    /// negative caption), the video rows differ from both, and identical captions leave the video
    /// rows at the positive result.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_block_guides_only_video_rows() {
        let dev = Device::Cpu;
        let cfg = MochiDitConfig {
            num_layers: 1,
            ..tiny_full_cfg()
        };
        let mut wmap = HashMap::new();
        insert_block(&mut wmap, &cfg, "transformer_blocks.0", &dev);
        // Unit-scale weights and activations, so the two captions attend measurably differently.
        let wmap = wmap
            .into_iter()
            .map(|(k, v)| (k, (v * 20.0).unwrap()))
            .collect::<HashMap<_, _>>();
        let vb = VarBuilder::from_tensors(wmap, DType::F32, &dev);
        let block =
            MochiTransformerBlock::load(&vb.pp("transformer_blocks").pp(0), &cfg, false).unwrap();
        // `rnd` seeds only shift the phase by `seed * 1e-6`; spread them so the fills are distinct.
        let unit =
            |shape: &[usize], seed: u64| (rnd(shape, seed * 1_000_003_000, &dev) * 20.0).unwrap();

        // 4 video tokens; a 3-token positive caption (one pad) and a 2-token negative caption.
        let hidden = unit(&[1, 4, 16], 100);
        let temb = unit(&[1, 16], 102);
        let positive = unit(&[1, 3, 8], 101);
        let negative = unit(&[1, 2, 8], 104);
        let positive_mask = Tensor::from_vec(vec![1.0f32, 1.0, 0.0], (1, 3), &dev).unwrap();
        let negative_mask = Tensor::from_vec(vec![1.0f32, 1.0], (1, 2), &dev).unwrap();
        let pf = rnd(&[3, 2, 4], 103, &dev);
        let rope = MochiRope::new(&pf, 1, 2, 2, &dev).unwrap();
        let plain = |text: &Tensor, mask: &Tensor| {
            block
                .forward(
                    &hidden,
                    text,
                    &temb,
                    &rope,
                    &build_joint_mask(mask, 4).unwrap(),
                )
                .unwrap()
        };
        let config = nag_config();
        let guided = |neg: &Tensor, neg_mask: &Tensor| {
            let layout =
                gen_core_family::mochi::mochi_nag_layout(4, 3, neg.dim(1).unwrap()).unwrap();
            let text = Tensor::cat(&[&positive, neg], 1).unwrap();
            let mask = Tensor::cat(&[&positive_mask, neg_mask], 1).unwrap();
            block
                .forward_guided(
                    &hidden,
                    &text,
                    &temb,
                    &rope,
                    &build_joint_mask(&mask, 4).unwrap(),
                    Some(AttnNag {
                        layout: &layout,
                        config: &config,
                    }),
                )
                .unwrap()
        };

        let (h_pos, e_pos) = plain(&positive, &positive_mask);
        let (_, e_neg) = plain(&negative, &negative_mask);
        let (h_nag, e_nag) = guided(&negative, &negative_mask);
        assert_eq!(h_nag.dims(), &[1, 4, 16]);
        assert_eq!(e_nag.dims(), &[1, 5, 8]);
        let finite = |t: &Tensor| {
            t.flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
                .iter()
                .all(|x| x.is_finite())
        };
        assert!(finite(&h_nag) && finite(&e_nag));
        let positive_rows = max_diff(&e_nag.narrow(1, 0, 3).unwrap(), &e_pos);
        let negative_rows = max_diff(&e_nag.narrow(1, 3, 2).unwrap(), &e_neg);
        let branches = max_diff(&e_pos.narrow(1, 0, 2).unwrap(), &e_neg);
        assert!(
            positive_rows < 1e-4,
            "positive caption rows {positive_rows:e}"
        );
        assert!(
            negative_rows < 1e-4,
            "negative caption rows {negative_rows:e}"
        );
        assert!(branches > 1e-2, "the captions differ: {branches:e}");
        let video = max_diff(&h_nag, &h_pos);
        assert!(video > 1e-2, "video rows are guided: {video:e}");

        // A negative caption equal to the positive one guides nothing.
        let (h_same, e_same) = guided(&positive, &positive_mask);
        assert!(max_diff(&h_same, &h_pos) < 1e-4);
        assert!(max_diff(&e_same.narrow(1, 0, 3).unwrap(), &e_pos) < 1e-4);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_block_guides_only_video_rows"
        );
    }

    /// SW-7522 proof: the denoise loop of an active NAG request runs exactly one positive pass per
    /// step (batch 1, CFG collapsed; counted) through the guided forward, with the NAG negative
    /// caption; the model-level wiring of that forward (`[positive | negative]` text stream and key
    /// mask, the shared layout, the positive-only timestep embedding) is the by-hand one; `phi` 0 or
    /// `alpha` 0 resolves to no NAG, encodes what NAG off encodes and is bit-identical to it, through
    /// the shared policy of the route's declared capability.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_denoise_is_one_guided_pass_and_zero_controls_are_nag_off() {
        use crate::pipeline::{conditioning_from, denoise_schedule};
        use crate::text_encoder::MochiTextConditioning;
        use candle_gen::gen_core::{FeatureParams, GenerationRequest};
        use gen_core_family::mochi::MochiEuler;

        let dev = Device::Cpu;
        let cfg = tiny_full_cfg();
        let vb = VarBuilder::from_tensors(tiny_full_weights(&cfg, &dev), DType::F32, &dev);
        let model = MochiTransformer3DModel::new(vb, &cfg, &dev).unwrap();
        let caps = crate::descriptor().capabilities;
        let init = rnd(&[1, 4, 1, 4, 4], 300, &dev);
        let sigmas = gen_core_family::mochi::inverted_sigmas(2, 1.0);
        let request = |nag: Option<NagConfig>| GenerationRequest {
            prompt: "kitten".into(),
            negative_prompt: Some("cfg negative".into()),
            guidance: Some(1.0),
            steps: Some(2),
            features: FeatureParams {
                nag,
                ..Default::default()
            },
            ..Default::default()
        };
        let fake_t5 = |prompt: &str| -> Result<MochiTextConditioning> {
            // Distinct fills per prompt (`rnd` seeds only shift its phase by `seed * 1e-6`). The
            // NAG negative is shorter and differently padded than the positive, so a text stream or
            // key mask assembled in the wrong order, or from the wrong caption, cannot line up.
            let seed = prompt.bytes().map(u64::from).sum::<u64>() * 1_000_003_000;
            let mask: &[f32] = if prompt == "blurry" {
                &[1.0, 0.0]
            } else {
                &[1.0, 1.0, 0.0]
            };
            Ok(MochiTextConditioning {
                prompt_embeds: rnd(&[1, mask.len(), 16], seed, &dev),
                prompt_attention_mask: Tensor::from_vec(mask.to_vec(), (1, mask.len()), &dev)?,
            })
        };
        let run = |req: &GenerationRequest| {
            let nag = caps.resolve_nag(req).unwrap();
            let mut prompts = Vec::new();
            let conditioning = conditioning_from(req, nag, |prompt| {
                prompts.push(prompt.to_owned());
                fake_t5(prompt)
            })
            .unwrap();
            let latents = denoise_schedule(
                &model,
                &init,
                &conditioning.enc,
                &conditioning.enc_mask,
                &sigmas,
                conditioning.step_guidance(1.0, nag).unwrap(),
                &CancelFlag::new(),
                &mut |_| {},
            )
            .unwrap();
            (
                latents.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                prompts,
            )
        };

        let (off, off_prompts) = run(&request(None));
        assert_eq!(off_prompts, ["kitten", "cfg negative"]);
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let zero = NagConfig {
                phi,
                alpha,
                ..nag_config()
            };
            let (latents, prompts) = run(&request(Some(zero)));
            assert_eq!(
                prompts, off_prompts,
                "phi {phi} alpha {alpha}: no extra encode"
            );
            assert!(
                latents
                    .iter()
                    .map(|x| x.to_bits())
                    .eq(off.iter().map(|x| x.to_bits())),
                "phi {phi} alpha {alpha} is bit-identical to NAG off"
            );
        }

        forward_log::take();
        let (guided, prompts) = run(&request(Some(nag_config())));
        assert_eq!(
            prompts,
            ["kitten", "blurry"],
            "the NAG negative, never the CFG one"
        );
        assert!(guided.iter().all(|x| x.is_finite()));
        assert!(guided != off, "NAG changes the trajectory");
        // Exactly one transformer forward per step: batch 1, NAG-guided, over the positive (3) and
        // negative (2) caption rows; no CFG batch-2 forward and no extra negative forward.
        let steps = sigmas.len() - 1;
        let one_pass = forward_log::ForwardRecord {
            batch: 1,
            text_rows: 3 + 2,
            nag: true,
        };
        assert_eq!(forward_log::take(), vec![one_pass; steps]);

        let config = nag_config();
        let positive = fake_t5("kitten").unwrap();
        let negative = fake_t5("blurry").unwrap();
        let cancel = CancelFlag::new();
        fn nag_text<'a>(
            text: &'a MochiTextConditioning,
            config: &'a NagConfig,
        ) -> MochiNagText<'a> {
            MochiNagText {
                embeds: &text.prompt_embeds,
                mask: &text.prompt_attention_mask,
                config,
            }
        }
        // The model-level NAG wiring by hand, without `forward_guided`: the timestep embedding over
        // the positive caption alone; the text stream `[positive | negative]` with its key mask in
        // the same order; the shared Mochi layout over (video, positive, negative) rows; every block
        // guided; then the final norm, projection and unpatchify.
        let by_hand_forward = |hidden: &Tensor,
                               timestep: &Tensor,
                               pos: &MochiTextConditioning,
                               neg: &MochiTextConditioning|
         -> Result<Tensor> {
            let (b, c, f, h, wd) = hidden.dims5()?;
            let p = cfg.patch_size;
            let (ph, pw, inner) = (h / p, wd / p, cfg.inner_dim());
            let (temb, pos_stream) = model.time_embed.forward(
                timestep,
                &pos.prompt_embeds,
                &pos.prompt_attention_mask,
            )?;
            let neg_stream = model.time_embed.caption(&neg.prompt_embeds)?;
            let layout = gen_core_family::mochi::mochi_nag_layout(
                f * ph * pw,
                pos_stream.dim(1)?,
                neg_stream.dim(1)?,
            )?;
            let mut text = Tensor::cat(&[&pos_stream, &neg_stream], 1)?;
            let mask = Tensor::cat(&[&pos.prompt_attention_mask, &neg.prompt_attention_mask], 1)?;
            let x = hidden
                .permute((0, 2, 1, 3, 4))?
                .reshape((b * f, c, h, wd))?
                .contiguous()?
                .conv2d(&model.patch_w, 0, p, 1, 1)?
                .broadcast_add(&model.patch_b.reshape((1, inner, 1, 1))?)?;
            let mut hs = x
                .reshape((b * f, inner, ph * pw))?
                .transpose(1, 2)?
                .contiguous()?
                .reshape((b, f * ph * pw, inner))?;
            let rope = MochiRope::new(&model.pos_frequencies, f, ph, pw, &dev)?;
            let joint_mask = build_joint_mask(&mask, hs.dim(1)?)?;
            let MochiBlocks::Resident(blocks) = &model.blocks else {
                unreachable!("the proof model is resident");
            };
            for block in blocks {
                (hs, text) = block.forward_guided(
                    &hs,
                    &text,
                    &temb,
                    &rope,
                    &joint_mask,
                    Some(AttnNag {
                        layout: &layout,
                        config: &config,
                    }),
                )?;
            }
            let emb = linear_b(&silu(&temb)?, &model.norm_out_w, &model.norm_out_b)?;
            let so = chunk_last(&emb, 2)?;
            let hs = layer_modulate(&hs, 1e-6, &so[0], &so[1])?;
            let hs = linear_b(&hs, &model.proj_out_w, &model.proj_out_b)?;
            Ok(hs
                .reshape(vec![b, f, ph, pw, p, p, c])?
                .permute([0usize, 6, 1, 2, 4, 3, 5])?
                .contiguous()?
                .reshape((b, c, f, ph * p, pw * p))?)
        };

        // One forward: the model's NAG wiring is the by-hand one bit for bit; swapping the captions
        // moves it; a negative equal to the positive is the unguided batch-1 forward.
        let timestep = Tensor::from_vec(vec![500.0f32], 1, &dev).unwrap();
        let wired = model
            .forward_guided(
                &init,
                &positive.prompt_embeds,
                &timestep,
                &positive.prompt_attention_mask,
                Some(nag_text(&negative, &config)),
                &cancel,
            )
            .unwrap();
        let by_hand = by_hand_forward(&init, &timestep, &positive, &negative).unwrap();
        assert_eq!(
            max_diff(&wired, &by_hand),
            0.0,
            "the model-level NAG wiring"
        );
        let swapped = model
            .forward_guided(
                &init,
                &negative.prompt_embeds,
                &timestep,
                &negative.prompt_attention_mask,
                Some(nag_text(&positive, &config)),
                &cancel,
            )
            .unwrap();
        assert!(
            max_diff(&wired, &swapped) > 1e-4,
            "swapping the captions moves the output"
        );
        let same = model
            .forward_guided(
                &init,
                &positive.prompt_embeds,
                &timestep,
                &positive.prompt_attention_mask,
                Some(nag_text(&positive, &config)),
                &cancel,
            )
            .unwrap();
        let unguided = model
            .forward_cancellable(
                &init,
                &positive.prompt_embeds,
                &timestep,
                &positive.prompt_attention_mask,
                &cancel,
            )
            .unwrap();
        assert!(
            max_diff(&same, &unguided) < 1e-4,
            "a negative equal to the positive guides nothing"
        );
        assert!(max_diff(&wired, &unguided) > 1e-4, "NAG moves the forward");

        // The same trajectory by hand: one by-hand guided forward per step, no CFG combine.
        let mut x = init.clone();
        MochiEuler::run(
            &sigmas,
            &cancel,
            |step, t| -> Result<()> {
                let timestep = Tensor::from_vec(vec![t], 1, &dev)?;
                let velocity = by_hand_forward(&x, &timestep, &positive, &negative)?;
                x = crate::scheduler::advance(step, &sigmas, &velocity, &x)?;
                Ok(())
            },
            &mut |_| {},
        )
        .unwrap();
        let by_hand = x.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert!(guided
            .iter()
            .map(|v| v.to_bits())
            .eq(by_hand.iter().map(|v| v.to_bits())));

        #[cfg(feature = "model-inference-proof")]
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_denoise_is_one_guided_pass_and_zero_controls_are_nag_off");
    }
}

/// SW-6129: the Mochi AdaLN sites (RMSNormZero / LayerNormContinuous scale-only modulations, the
/// tanh-gated sandwich norms, the final AdaLayerNormContinuous) are the shared fused AdaLN over the
/// exact former chains.
#[cfg(test)]
mod adaln_route_tests {
    use super::*;
    use crate::nn::{layer_norm_no_affine, rms_weightless};

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let n: usize = dims.iter().product();
        let mut s = seed | 1;
        let v: Vec<f32> = (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, dev).unwrap()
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

    /// `x` `[2, 70, d]` and two `[2, d]` rows chunked out of a `[2, 4·d]` modulation (f32, the
    /// all-f32 DiT).
    fn operands(d: usize, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let x = values(&[2, 70, d], 1, 3.0, 0.2, dev);
        let c = values(&[2, 4 * d], 2, 0.6, 0.0, dev)
            .chunk(4, D::Minus1)
            .unwrap();
        (x, c[0].clone(), c[1].clone())
    }

    /// CPU: every fused form is bit-identical to its former site (visual 3072, text 1536).
    #[test]
    fn adaln_sites_match_the_former_chains() {
        for d in [1536usize, 3072] {
            let (x, a, b) = operands(d, &Device::Cpu);
            let eps = 1e-6;
            let former_scale = rms_weightless(&x, eps)
                .unwrap()
                .broadcast_mul(&scale_plus_one_seq(&a).unwrap())
                .unwrap();
            assert_eq!(
                bits(&rms_scale(&x, eps, &a).unwrap()),
                bits(&former_scale),
                "{d}"
            );
            let former_gate = rms_weightless(&x, eps)
                .unwrap()
                .broadcast_mul(&tanh_gate_seq(&a).unwrap())
                .unwrap();
            assert_eq!(
                bits(&rms_gate(&x, eps, &a).unwrap()),
                bits(&former_gate),
                "{d}"
            );
            let former_out = layer_norm_no_affine(&x, eps)
                .unwrap()
                .broadcast_mul(&scale_plus_one_seq(&a).unwrap())
                .unwrap()
                .broadcast_add(&b.unsqueeze(1).unwrap())
                .unwrap();
            assert_eq!(
                bits(&layer_modulate(&x, eps, &a, &b).unwrap()),
                bits(&former_out),
                "{d}"
            );
        }
    }

    /// CUDA (the all-f32 DiT; the name follows the epic's smoke convention): the three forms take
    /// the fused kernel, bit-identical to the switch-off reference.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 3;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x, a, b) = operands(3072, &dev);
        let run = || {
            Tensor::cat(
                &[
                    rms_scale(&x, 1e-6, &a).unwrap(),
                    rms_gate(&x, 1e-6, &b).unwrap(),
                    layer_modulate(&x, 1e-6, &a, &b).unwrap(),
                ],
                0,
            )
            .unwrap()
        };
        let start = ADALN_PATH.thread_counts();
        let fused = run();
        let on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((on.fused, on.reference_total()), (CALLS, 0), "{on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let reference = run();
        let off = ADALN_PATH.thread_counts().since(&start);
        ADALN_PATH.set_enabled(Some(true));
        assert_eq!(off.reference_for("disabled"), CALLS, "{off}");
        let (f, r) = (bits(&fused), bits(&reference));
        let mismatches = f.iter().zip(&r).filter(|(a, b)| a != b).count();
        println!(
            "mochi adaln (f32, d 3072, scale / gate / out): {mismatches} of {} differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0);
    }
}
