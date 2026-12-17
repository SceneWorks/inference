//! Mochi 1 **AsymmDiT** denoiser — port of `MochiTransformer3DModel` + `MochiTransformerBlock` +
//! `MochiAttnProcessor2_0` (diffusers `transformer_mochi.py` / `attention_processor.py`).
//!
//! A dual-stream MMDiT: a **visual** stream (patch-embedded latent tokens, `inner_dim = 3072`) and a
//! **text** stream (caption-projected T5 tokens, `pooled_projection_dim = 1536`) that interact only
//! through a single **joint** attention per block. Each block:
//!
//!  1. modulates both streams with `MochiRMSNormZero` (weightless f32 RMS-norm → `(1 + scale)`);
//!  2. runs joint attention — visual `to_{q,k,v}` (3072→3072) and text `add_{q,k,v}_proj`
//!     (1536→3072), per-head `qk_norm` (weighted RMS, eps 1e-5) on q/k **and** the added q/k, learned
//!     3-D RoPE on the **visual** q/k only, then one masked SDPA over the concatenated
//!     `[visual | text]` keys (padded text keys get additive `−inf`), split back to `to_out`
//!     (3072→3072) + `to_add_out` (3072→1536);
//!  3. applies **tanh-gated** dual residuals (`MochiModulatedRMSNorm`) and a SwiGLU FFN per stream.
//!
//! The final block is `context_pre_only` — it drops the text-stream output path (no `to_add_out` /
//! `ff_context`, and `norm1_context` is a `MochiLayerNormContinuous` instead).
//!
//! **Compute precision.** The model runs at a *compute dtype* threaded in as the `dtype` argument to
//! `from_weights` (the weights load at that dtype). Production loads **bf16** — the reference's native
//! precision and the Wan/LTX production path — while the parity suites load **f32** (the high-precision
//! truth the bf16 goldens are a rounding of). The discipline mirrors Wan: the residual / modulation /
//! norm / RoPE stream stays **f32** (`rms_*` and RoPE upcast internally), and each tensor is cast to the
//! compute dtype only at the **matmul / conv / SDPA boundary** (via [`MochiLinear::forward`] and the
//! explicit casts around the joint SDPA + patch conv). Because every such cast keys off the *local weight
//! dtype*, the f32 path is a no-op cast at every site and stays bit-identical to the goldens.

use std::path::{Path, PathBuf};

use mlx_rs::fast::layer_norm;
use mlx_rs::ops::{
    add, concatenate_axis, log, matmul, maximum, mean_axis, multiply, rsqrt, split, sum_axis,
};
use mlx_rs::{Array, Dtype};

use mlx_gen::attention::{
    AttentionBudget, AttentionChunkAxis, AttentionOp, AttentionPlan, AttnInputs, AttnMask,
    AttnPolicy,
};
use mlx_gen::block_stack::{
    AtomicBlockStackDiagnostics, BlockGroupKind, BlockGroupLayout, BlockStackConfig,
    BlockStackDiagnostics, BlockStackLayout, MlxBlockStack, NoopBlockHooks,
};
use mlx_gen::gen_core::attention::AttnScale;
use mlx_gen::gen_core::nag::AttnNag;
use mlx_gen::gen_core::NagConfig;

use mlx_gen::gen_core::safetensors_shards::{
    resolve_directory_safetensors_shards, resolve_indexed_safetensors_shards, snapshot_shard_roots,
};
use mlx_gen::nn::{conv2d, quantized_matmul_with_bias, silu, timestep_sincos};
use mlx_gen::qkv::{
    self, AttnPrepSpec, NormDtype, QkNormSpec, QkvHeads, QkvSource, RopeDtype, RopeSpec, RopeStyle,
    RopeTables, StreamOrder,
};
use mlx_gen::weights::{join, Weights};
use mlx_gen::{CancelFlag, Error, Result};

use crate::rope::MochiRope;

static BLOCK_STACK_DIAGNOSTICS: AtomicBlockStackDiagnostics = AtomicBlockStackDiagnostics::new();

/// Reset the process-wide block-stack diagnostics for MLX Mochi AsymmDiT (`SW-7441`).
pub fn reset_block_stack_diagnostics() {
    BLOCK_STACK_DIAGNOSTICS.reset();
}

/// Snapshot unified [`BlockStackDiagnostics`] since the last reset (`SW-7441`).
pub fn block_stack_diagnostics() -> BlockStackDiagnostics {
    BLOCK_STACK_DIAGNOSTICS.snapshot()
}

/// Resolve and preflight the confined AsymmDiT safetensors shards under `<root>/transformer/`.
pub fn resolve_transformer_shard_paths(root: &Path) -> Result<(PathBuf, Vec<PathBuf>)> {
    let dir = root.join("transformer");
    let roots = snapshot_shard_roots(&dir).map_err(|e| Error::Msg(e.to_string()))?;
    let paths = match resolve_indexed_safetensors_shards(
        &dir,
        "diffusion_pytorch_model.safetensors.index.bf16.json",
        &roots,
    )
    .map_err(|e| Error::Msg(e.to_string()))?
    {
        Some(paths) => paths,
        None => resolve_directory_safetensors_shards(&dir, &roots)
            .map_err(|e| Error::Msg(e.to_string()))?,
    };
    let paths: Vec<_> = paths.into_iter().map(|path| path.loader_path).collect();
    let _plan_receipt = crate::weight_plan::preflight_mochi_shards(
        &crate::weight_plan::mochi_transformer_plan(),
        "transformer",
        &paths,
        &dir,
    )?;
    Ok((dir, paths))
}

/// Load the AsymmDiT transformer weights from `<root>/transformer/` — the **bf16** variant shards
/// referenced by `diffusion_pytorch_model.safetensors.index.bf16.json` (the f32 set on the hub is
/// incomplete; the reference loads `variant="bf16"`). Weights are returned **as-is** (bf16); each
/// module casts the tensors it reads to its working dtype at construction, so only the tensors a given
/// block/model actually touches are upcast (block_parity builds one block → casts one block's weights).
pub fn load_transformer_weights(root: &Path) -> Result<Weights> {
    let (dir, paths) = resolve_transformer_shard_paths(root)?;
    Weights::from_paths(&paths, &dir)
}

/// A pre-quantized tier's affine-quant geometry, read from the tier dir's `split_model.json` (the
/// [`crate::config::MochiSplitModel`] manifest). When present on [`MochiDitConfig`], the packed-load
/// path ([`MochiLinear::load`]) consumes the on-disk `.weight`(u32)/`.scales`/`.biases` packs for the
/// [`MOCHI_QUANT_SUFFIXES`](crate::convert::MOCHI_QUANT_SUFFIXES) Linears instead of loading dense
/// weights. `bits` (4 → Q4, 8 → Q8) and `group` (the group-scale width, 64) must match the packing
/// `convert.rs` emitted — they are read from the manifest, never hardcoded.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MochiQuant {
    /// Quantization bits (4 → Q4, 8 → Q8).
    pub bits: i32,
    /// Affine-quant group size (the reference/mflux default 64).
    pub group: i32,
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
    pub eps: f32,
    /// `Some` iff the transformer weights are a pre-quantized tier (the tier dir's `split_model.json`
    /// carries `quantized:true`). Drives the packed-load path; `None` = dense (the default / the raw
    /// bf16 snapshot). Rides on the config so the parity-tested `from_weights(w, cfg, dtype)` seam is
    /// unchanged — mirrors `WanModelConfig.quantization`.
    pub quantization: Option<MochiQuant>,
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
            quantization: None,
        }
    }
}

impl MochiDitConfig {
    /// `inner_dim = num_heads · head_dim`.
    pub fn inner_dim(&self) -> usize {
        self.num_heads * self.head_dim
    }
}

/// Per-head `qk_norm` epsilon (`MochiAttention(eps=1e-5)`), distinct from the block's `1e-6`.
const QK_NORM_EPS: f32 = 1e-5;

// ---------------------------------------------------------------------------- primitives

/// `y = x · Wᵀ` for a stored `[out, in]` weight, no bias. Batched over any leading dims.
fn linear_nb(x: &Array, w: &Array) -> Result<Array> {
    Ok(matmul(x, w.t())?)
}

/// `y = x · Wᵀ + b` (mlx-gen core fused `addmm`).
fn linear_b(x: &Array, w: &Array, b: &Array) -> Result<Array> {
    mlx_gen::nn::linear(x, w, b)
}

/// A DiT projection Linear that is **dense** (raw `[out, in]` weight) or **quantized** (group-wise
/// affine `.weight`(u32)/`.scales`/`.biases` packs). The visual/text attention `to_q/k/v` +
/// `to_out.0`/`to_add_out` and the SwiGLU `net.0.proj`/`net.2` are quantized in a pre-quantized tier
/// (they carry `.scales` on disk); every other tensor (norms, adaLN modulation, patchify, pooler,
/// caption/time embed, proj_out) stays dense. `.scales` presence is the per-Linear signal, exactly as
/// the Wan packed-load path and mirroring the reference `nn.quantize` predicate.
///
/// Public so the quant-parity gate (`tests/quant_parity.rs`) can drive the exact packed-load compute
/// path (`.scales` probe → `quantized_matmul`) on a single Linear slice.
#[derive(Clone)]
pub enum MochiLinear {
    Native(mlx_gen::adapters::AdaptableLinear, Dtype),
    /// Dense base — `matmul(x, Wᵀ)` (`+ b` fused via `addmm` when biased). Bit-identical to the
    /// previous raw-`Array` path (f32 activations make `addmm == matmul + add`).
    Dense {
        w: Array,
        b: Option<Array>,
    },
    /// Quantized base — `quantized_matmul` (fp32-accumulate) over the packed weight, then optional
    /// dense-bias add. Activations are cast to `compute` before the matmul, matching the Wan path
    /// (bf16 activations × quantized weights in production; f32 in the parity suites).
    Quant {
        wq: Array,
        scales: Array,
        biases: Array,
        b: Option<Array>,
        group: i32,
        bits: i32,
        /// Activation compute dtype (the `dtype` passed to [`MochiLinear::load`]). The packed
        /// weight is dtype-free (u32 codes); the activation is cast to this before `quantized_matmul`.
        compute: Dtype,
    },
}

impl MochiLinear {
    /// Load `{prefix}.weight` (+ `{prefix}.bias` when `bias`). When `quant` is `Some` **and** this
    /// Linear carries a `{prefix}.scales` pack on disk, consume the packed parts directly (the
    /// pre-quantized tier / `convert.rs` output). Otherwise load dense at `dtype`. The `.scales` probe
    /// is what makes a single tier dir mix packed attention/FFN Linears with dense norms/embeds.
    pub fn load(
        w: &Weights,
        prefix: &str,
        bias: bool,
        quant: Option<MochiQuant>,
        dtype: Dtype,
    ) -> Result<Self> {
        if let Some(native) = mlx_gen::quant::native_lin(w, prefix, bias)? {
            return Ok(Self::Native(native, dtype));
        }
        let wkey = format!("{prefix}.weight");
        let bkey = format!("{prefix}.bias");
        if let (Some(q), Some(scales)) = (quant, w.get(&format!("{prefix}.scales"))) {
            // Packed parts are consumed as-is (u32 codes + bf16 scales/biases) — no re-quantize.
            let b = if bias {
                Some(w.require(&bkey)?.clone())
            } else {
                w.get(&bkey).cloned()
            };
            return Ok(MochiLinear::Quant {
                wq: w.require(&wkey)?.clone(),
                scales: scales.clone(),
                biases: w.require(&format!("{prefix}.biases"))?.clone(),
                b,
                group: q.group,
                bits: q.bits,
                compute: dtype,
            });
        }
        let b = if bias {
            Some(w.require(&bkey)?.as_dtype(dtype)?)
        } else {
            None
        };
        Ok(MochiLinear::Dense {
            w: w.require(&wkey)?.as_dtype(dtype)?,
            b,
        })
    }

    /// The activation compute dtype this Linear expects at its matmul boundary — the weight dtype for a
    /// dense Linear, the stored `compute` for a quantized one. Callers cast joint-attention q/k/v (which
    /// leave the f32 RoPE/norm stream) to this before the shared SDPA.
    pub fn compute_dtype(&self) -> Dtype {
        match self {
            Self::Native(_, dtype) => *dtype,
            MochiLinear::Dense { w, .. } => w.dtype(),
            MochiLinear::Quant { compute, .. } => *compute,
        }
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        match self {
            // Cast the (f32-stream) activation to the weight dtype so the matmul runs at the compute
            // precision (bf16 in production; a no-op in the f32 parity path — weight is f32 there).
            Self::Native(native, dtype) => native.forward(&x.as_dtype(*dtype)?),
            MochiLinear::Dense { w, b } => {
                let x = x.as_dtype(w.dtype())?;
                match b {
                    Some(b) => linear_b(&x, w, b),
                    None => linear_nb(&x, w),
                }
            }
            MochiLinear::Quant {
                wq,
                scales,
                biases,
                b,
                group,
                bits,
                compute,
            } => {
                let x = x.as_dtype(*compute)?;
                quantized_matmul_with_bias(&x, wq, scales, biases, b.as_ref(), *group, *bits)
            }
        }
    }
}

/// Weightless RMS norm over the last axis, computed in f32 (`RMSNorm(0, eps, False)` —
/// `MochiRMSNormZero.norm` / `MochiModulatedRMSNorm.norm`). `x / sqrt(mean(x²) + eps)`.
fn rms_weightless(x: &Array, eps: f32) -> Result<Array> {
    let xf = x.as_dtype(Dtype::Float32)?;
    let ms = mean_axis(&xf.square()?, -1, true)?;
    Ok(multiply(&xf, &rsqrt(&add(&ms, Array::from_f32(eps))?)?)?)
}

// The weighted RMS norm that used to live here (`MochiRMSNorm(dim_head, eps, True)` — the per-head
// `qk_norm`) is now `mlx_gen::qkv::NormDtype::EagerF32` (SC-18319): the identical
// `rms_weightless(x, eps) · weight.astype(f32)`, i.e. the EAGER f32 formulation rather than MLX's
// fused `fast::rms_norm`, which is what Mochi's parity goldens were taken against.

/// `emb.chunk(n, dim=1)` — split a `[B, n·d]` modulation vector into `n` `[B, d]` parts (order
/// preserved). Used for the `(scale_msa, gate_msa, scale_mlp, gate_mlp)` unpacking.
fn chunk_last(x: &Array, n: i32) -> Result<Vec<Array>> {
    Ok(split(x, n, x.shape().len() as i32 - 1)?)
}

/// `x[:, None, :]` — insert a length-1 sequence axis so a `[B, d]` modulation broadcasts over
/// `[B, S, d]`.
fn unsqueeze1(x: &Array) -> Result<Array> {
    Ok(x.expand_dims(1)?)
}

// ---------------------------------------------------------------------------- SwiGLU FFN

/// SwiGLU feed-forward (`FeedForward(activation="swiglu", bias=False)`): `proj` (`d → 2·inner`),
/// split into `(value, gate)`, `value · silu(gate)`, then `out` (`inner → d`). Both projections are
/// quantized in a pre-quantized tier (`net.0.proj` / `net.2` — see [`MochiLinear`]).
#[derive(Clone)]
struct SwiGlu {
    proj: MochiLinear, // [2·inner, d]
    out: MochiLinear,  // [d, inner]
}

impl SwiGlu {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        quant: Option<MochiQuant>,
        dtype: Dtype,
    ) -> Result<Self> {
        Ok(Self {
            proj: MochiLinear::load(w, &join(prefix, "net.0.proj"), false, quant, dtype)?,
            out: MochiLinear::load(w, &join(prefix, "net.2"), false, quant, dtype)?,
        })
    }

    fn forward(&self, x: &Array) -> Result<Array> {
        let h = self.proj.forward(x)?;
        let parts = chunk_last(&h, 2)?;
        let gated = mlx_gen::mlp::swiglu(&parts[1], &parts[0])?;
        self.out.forward(&gated)
    }
}

// ---------------------------------------------------------------------------- attention

/// Mochi joint attention (`MochiAttention` + `MochiAttnProcessor2_0`). The `to_q/k/v`, added
/// `add_{q,k,v}_proj`, `to_out.0`, and `to_add_out` projections are quantized in a pre-quantized tier
/// (they carry `.scales` on disk); the per-head `qk_norm` weights stay dense.
#[derive(Clone)]
pub struct MochiAttention {
    to_q: MochiLinear,
    to_k: MochiLinear,
    to_v: MochiLinear,
    add_q: MochiLinear,
    add_k: MochiLinear,
    add_v: MochiLinear,
    norm_q: Array,
    norm_k: Array,
    norm_added_q: Array,
    norm_added_k: Array,
    /// `to_out.0` (biased).
    to_out: MochiLinear,
    /// `to_add_out` (biased) — absent when `context_pre_only`.
    to_add_out: Option<MochiLinear>,
    num_heads: usize,
    head_dim: usize,
    attn_budget: AttentionBudget,
}

impl MochiAttention {
    fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MochiDitConfig,
        context_pre_only: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        let q = cfg.quantization;
        let lin = |name: &str, bias: bool| -> Result<MochiLinear> {
            MochiLinear::load(w, &join(prefix, name), bias, q, dtype)
        };
        let arr =
            |name: &str| -> Result<Array> { Ok(w.require(&join(prefix, name))?.as_dtype(dtype)?) };
        let to_add_out = if context_pre_only {
            None
        } else {
            Some(lin("to_add_out", true)?)
        };
        Ok(Self {
            to_q: lin("to_q", false)?,
            to_k: lin("to_k", false)?,
            to_v: lin("to_v", false)?,
            add_q: lin("add_q_proj", false)?,
            add_k: lin("add_k_proj", false)?,
            add_v: lin("add_v_proj", false)?,
            norm_q: arr("norm_q.weight")?,
            norm_k: arr("norm_k.weight")?,
            norm_added_q: arr("norm_added_q.weight")?,
            norm_added_k: arr("norm_added_k.weight")?,
            to_out: lin("to_out.0", true)?,
            to_add_out,
            num_heads: cfg.num_heads,
            head_dim: cfg.head_dim,
            attn_budget: AttentionBudget::UNBOUNDED,
        })
    }

    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
    }

    // The `[B, S, inner]` → `[B, S, heads, head_dim]` split that used to live here is now
    // `qkv::prepare`'s stage 3 (SC-18319) — the identical reshape.

    /// Joint attention. `visual [B, Sv, inner]`, `text [B, St, pooled]`, and `joint_mask` is the
    /// prebuilt additive mask `[B, 1, 1, Sv+St]` shared by every transformer block.
    /// Returns `(visual_out [B, Sv, inner], Some(text_out [B, St, pooled]))` (text `None` when
    /// `context_pre_only`).
    pub fn forward(
        &self,
        visual: &Array,
        text: &Array,
        rope: &MochiRope,
        joint_mask: &Array,
    ) -> Result<(Array, Option<Array>)> {
        self.forward_guided(visual, text, rope, joint_mask, None)
    }

    /// [`Self::forward`] with an optional NAG declaration of the packed `[visual | text]` rows
    /// (`gen_core_family::mochi::mochi_nag_layout`: the text holds the positive caption followed by
    /// the negative one). With `nag` the joint call runs through the shared [`mlx_gen::nag::attend`];
    /// without it the call is the unguided one, unchanged.
    pub fn forward_guided(
        &self,
        visual: &Array,
        text: &Array,
        rope: &MochiRope,
        joint_mask: &Array,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Option<Array>)> {
        let sv = visual.shape()[1];
        let st = text.shape()[1];

        // SC-18319 — the shared prologue, once per stream. Mochi's knob selection: separate q/k/v
        // (knob 9); per-head qk_norm in the **eager** f32 formulation (knob 1 + `NormDtype::EagerF32`
        // — `MochiRMSNorm(dim_head, eps, True)` is `RMSNorm(0, eps, False)` followed by a weight
        // multiply, which is what the parity goldens were taken against, not MLX's fused
        // `fast::rms_norm`); adjacent-pair rotation (knob 2) from **per-head** tables
        // (`[seq, heads, head_dim/2]` — Mochi's `pos_frequencies` are per attention head) applied to
        // the **visual stream only** (knob 5: the text stream is deliberately never rotated);
        // token-major; and a `[visual, text]` join (knob 11).
        let n_heads = self.num_heads as i32;
        let head_dim = self.head_dim as i32;
        let visual_spec = AttnPrepSpec::new(n_heads, head_dim)
            .with_qk_norm(
                QkNormSpec::per_head(&self.norm_q, &self.norm_k, QK_NORM_EPS)
                    .with_dtype(NormDtype::EagerF32),
            )
            .with_rope(RopeSpec {
                style: RopeStyle::AdjacentPair,
                q: Some(RopeTables::new(&rope.cos, &rope.sin)),
                k: Some(RopeTables::new(&rope.cos, &rope.sin)),
                // Knob 12 — `rope::MochiRope::apply` promotes and does NOT cast back. The stream is
                // already f32 here (the `EagerF32` QK-norm left it so), which makes this a no-op —
                // but it is stated rather than defaulted.
                dtype: RopeDtype::Promoted,
                ..RopeSpec::default()
            });
        let vis_heads = qkv::prepare(
            QkvSource::Separate {
                q: &self.to_q.forward(visual)?,
                k: &self.to_k.forward(visual)?,
                v: &self.to_v.forward(visual)?,
            },
            &visual_spec,
        )?;
        let text_spec = AttnPrepSpec::new(n_heads, head_dim).with_qk_norm(
            QkNormSpec::per_head(&self.norm_added_q, &self.norm_added_k, QK_NORM_EPS)
                .with_dtype(NormDtype::EagerF32),
        );
        let txt_heads = qkv::prepare(
            QkvSource::Separate {
                q: &self.add_q.forward(text)?,
                k: &self.add_k.forward(text)?,
                v: &self.add_v.forward(text)?,
            },
            &text_spec,
        )?;

        // q/k left the f32 RoPE/norm stream and v is at the compute dtype — cast all three (and the
        // mask) to the compute dtype so the SDPA runs at bf16 in production (a no-op in the f32
        // parity path).
        let cd = self.to_v.compute_dtype();
        let cast = |s: QkvHeads| -> Result<QkvHeads> {
            Ok(QkvHeads {
                q: s.q.as_dtype(cd)?,
                k: s.k.as_dtype(cd)?,
                v: s.v.as_dtype(cd)?,
            })
        };
        let joint = StreamOrder::ImageFirst.join(&cast(vis_heads)?, &cast(txt_heads)?)?;

        let scale = 1.0f32 / (self.head_dim as f32).sqrt();
        let policy = AttnPolicy::dense()
            .with_plan(AttentionPlan::budgeted(self.attn_budget))
            .with_chunk_axis(AttentionChunkAxis::QueryRows);
        let out = match nag {
            None => AttentionOp::attend_bhsd(
                &joint.q,
                &joint.k,
                &joint.v,
                scale,
                AttnMask::Additive(joint_mask),
                policy,
            )?,
            Some(nag) => mlx_gen::nag::attend(
                AttnInputs::new(&joint.q, &joint.k, &joint.v)
                    .with_mask(AttnMask::Additive(joint_mask))
                    .with_nag(nag),
                policy.with_scale(AttnScale::Explicit(scale)),
            )?,
        };

        // → [B, Sv+St, inner]; split back to visual / text.
        let out = qkv::merge_heads(&out)?;
        let vis_idx = Array::from_slice(&(0..sv).collect::<Vec<i32>>(), &[sv]);
        let txt_idx = Array::from_slice(&(sv..sv + st).collect::<Vec<i32>>(), &[st]);
        let vis = out.take_axis(&vis_idx, 1)?;
        let txt = out.take_axis(&txt_idx, 1)?;

        let hidden = self.to_out.forward(&vis)?;
        let enc = match &self.to_add_out {
            Some(l) => Some(l.forward(&txt)?),
            None => None,
        };
        Ok((hidden, enc))
    }
}

/// Build the additive joint attention mask `[B, 1, 1, num_visual + St]` at dtype `cd`: `0` for the
/// visual keys and valid text keys, `−inf` for padded text keys (`enc_mask == 0`). Broadcasts over
/// query + heads. This is the joint-SDPA equivalent of the reference's gather-valid-keys path: padded
/// keys get softmax weight 0, so the valid query rows are identical (padded text *query* rows differ —
/// masked out of the parity gate for `block_out.1`).
///
/// Built **on-device** (no host `as_slice` round-trip): the text-key additive term is `log(enc_mask)`,
/// which maps `1 → 0` and `0 → −∞` exactly (bit-identical additive mask to the old host loop), and the
/// visual keys are a zero pad. Called once per transformer forward, then shared by every attention
/// block at the model's compute dtype.
fn build_joint_mask(enc_mask: &Array, num_visual: i32, cd: Dtype) -> Result<Array> {
    let sh = enc_mask.shape();
    if sh.len() != 2 {
        return Err(Error::Msg(format!(
            "mochi attention: enc_mask must be [B, St], got {sh:?}"
        )));
    }
    let (b, st) = (sh[0], sh[1]);
    // Text keys: log(1) = 0 (valid), log(0) = −inf (padded).
    let text = log(&enc_mask.as_dtype(cd)?)?; // [B, St]
                                              // Visual keys: always valid → 0.
    let visual = Array::zeros::<f32>(&[b, num_visual])?.as_dtype(cd)?;
    let full = concatenate_axis(&[&visual, &text], 1)?; // [B, num_visual + St]
    Ok(full.reshape(&[b, 1, 1, num_visual + st])?)
}

// ---------------------------------------------------------------------------- block

/// `norm1_context` variant: a `MochiRMSNormZero` (non-final blocks) or a `MochiLayerNormContinuous`
/// (the final `context_pre_only` block).
#[derive(Clone)]
enum NormContext {
    /// `MochiRMSNormZero`: `linear [4·pooled, inner]` → 4 modulation chunks.
    Zero { lin_w: Array, lin_b: Array },
    /// `MochiLayerNormContinuous`: `linear_1 [pooled, inner]` → a single scale.
    Continuous { lin_w: Array, lin_b: Array },
}

/// One `MochiTransformerBlock` — the dual-stream MMDiT block.
#[derive(Clone)]
pub struct MochiTransformerBlock {
    norm1_w: Array, // [4·inner, inner]
    norm1_b: Array,
    norm1_context: NormContext,
    attn: MochiAttention,
    ff: SwiGlu,
    /// `None` on the final `context_pre_only` block — the text output path is dropped.
    ff_context: Option<SwiGlu>,
    eps: f32,
}

impl MochiTransformerBlock {
    /// Load block `prefix` (e.g. `transformer_blocks.0`). `context_pre_only` (the final block) drops
    /// the text output path.
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        cfg: &MochiDitConfig,
        context_pre_only: bool,
        dtype: Dtype,
    ) -> Result<Self> {
        let norm1_context = if context_pre_only {
            NormContext::Continuous {
                lin_w: w
                    .require(&join(prefix, "norm1_context.linear_1.weight"))?
                    .as_dtype(dtype)?,
                lin_b: w
                    .require(&join(prefix, "norm1_context.linear_1.bias"))?
                    .as_dtype(dtype)?,
            }
        } else {
            NormContext::Zero {
                lin_w: w
                    .require(&join(prefix, "norm1_context.linear.weight"))?
                    .as_dtype(dtype)?,
                lin_b: w
                    .require(&join(prefix, "norm1_context.linear.bias"))?
                    .as_dtype(dtype)?,
            }
        };
        let ff_context = if context_pre_only {
            None
        } else {
            Some(SwiGlu::from_weights(
                w,
                &join(prefix, "ff_context"),
                cfg.quantization,
                dtype,
            )?)
        };
        Ok(Self {
            norm1_w: w
                .require(&join(prefix, "norm1.linear.weight"))?
                .as_dtype(dtype)?,
            norm1_b: w
                .require(&join(prefix, "norm1.linear.bias"))?
                .as_dtype(dtype)?,
            norm1_context,
            attn: MochiAttention::from_weights(
                w,
                &join(prefix, "attn1"),
                cfg,
                context_pre_only,
                dtype,
            )?,
            ff: SwiGlu::from_weights(w, &join(prefix, "ff"), cfg.quantization, dtype)?,
            ff_context,
            eps: cfg.eps,
        })
    }

    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn.set_attention_budget(budget);
    }

    /// Forward the block. `hidden [B, Sv, inner]`, `enc [B, St, pooled]`, `temb [B, inner]`,
    /// `joint_mask [B, 1, 1, Sv+St]`. Returns the updated `(hidden, enc)`.
    pub fn forward(
        &self,
        hidden: &Array,
        enc: &Array,
        temb: &Array,
        rope: &MochiRope,
        joint_mask: &Array,
    ) -> Result<(Array, Array)> {
        self.forward_guided(hidden, enc, temb, rope, joint_mask, None)
    }

    /// [`Self::forward`] with an optional NAG declaration of the joint attention (see
    /// [`MochiAttention::forward_guided`]). Every text-stream op is token-wise, so under NAG `enc`
    /// carries the positive caption followed by the negative one and both share the block's
    /// modulation.
    pub fn forward_guided(
        &self,
        hidden: &Array,
        enc: &Array,
        temb: &Array,
        rope: &MochiRope,
        joint_mask: &Array,
        nag: Option<AttnNag<'_>>,
    ) -> Result<(Array, Array)> {
        let eps = self.eps;
        let silu_temb = silu(&temb.as_dtype(Dtype::Float32)?)?;
        // The adaLN modulation projections run at the compute dtype; the f32 SiLU(temb) is cast in at
        // the matmul boundary (a no-op in the f32 parity path). The chunked scales/gates then promote
        // the residual back to f32 via the `(1 + scale)` / `tanh(gate)` arithmetic below.
        let cd = self.norm1_w.dtype();
        let silu_temb_cd = silu_temb.as_dtype(cd)?;

        // norm1 (visual): (scale_msa, gate_msa, scale_mlp, gate_mlp).
        let emb = linear_b(&silu_temb_cd, &self.norm1_w, &self.norm1_b)?;
        let c = chunk_last(&emb, 4)?;
        let (scale_msa, gate_msa, scale_mlp, gate_mlp) = (&c[0], &c[1], &c[2], &c[3]);
        let norm_h = mlx_gen::nn::scale_modulate(
            &rms_weightless(hidden, eps)?,
            &unsqueeze1(scale_msa)?,
            false,
        )?;

        // norm1_context (text).
        let (norm_e, ctx_gates) = match &self.norm1_context {
            NormContext::Zero { lin_w, lin_b } => {
                let emb_c = linear_b(&silu_temb_cd, lin_w, lin_b)?;
                let cc = chunk_last(&emb_c, 4)?;
                let norm_e = mlx_gen::nn::scale_modulate(
                    &rms_weightless(enc, eps)?,
                    &unsqueeze1(&cc[0])?,
                    false,
                )?;
                (norm_e, Some((cc[1].clone(), cc[2].clone(), cc[3].clone())))
            }
            NormContext::Continuous { lin_w, lin_b } => {
                let scale_c = linear_b(&silu_temb_cd, lin_w, lin_b)?;
                let norm_e = mlx_gen::nn::scale_modulate(
                    &rms_weightless(enc, eps)?,
                    &unsqueeze1(&scale_c)?,
                    false,
                )?;
                (norm_e, None)
            }
        };

        // Joint attention.
        let (attn_h, attn_e) = self
            .attn
            .forward_guided(&norm_h, &norm_e, rope, joint_mask, nag)?;

        // Visual residuals: tanh-gated attn (norm2), SwiGLU FFN with (1+scale_mlp) mod (norm3),
        // tanh-gated ff (norm4).
        let hidden = mlx_gen::nn::gated_tanh(
            hidden,
            &unsqueeze1(gate_msa)?,
            &rms_weightless(&attn_h, eps)?,
        )?;
        let norm_h2 = mlx_gen::nn::scale_modulate(
            &rms_weightless(&hidden, eps)?,
            &unsqueeze1(scale_mlp)?,
            false,
        )?;
        let ff_out = self.ff.forward(&norm_h2)?;
        let hidden = mlx_gen::nn::gated_tanh(
            &hidden,
            &unsqueeze1(gate_mlp)?,
            &rms_weightless(&ff_out, eps)?,
        )?;

        // Text residuals (skipped on the final context_pre_only block).
        let enc = if let (Some((e_gate_msa, e_scale_mlp, e_gate_mlp)), Some(attn_e), Some(ff_ctx)) =
            (ctx_gates, attn_e, &self.ff_context)
        {
            let enc = mlx_gen::nn::gated_tanh(
                enc,
                &unsqueeze1(&e_gate_msa)?,
                &rms_weightless(&attn_e, eps)?,
            )?;
            let norm_e2 = mlx_gen::nn::scale_modulate(
                &rms_weightless(&enc, eps)?,
                &unsqueeze1(&e_scale_mlp)?,
                false,
            )?;
            let ff_e = ff_ctx.forward(&norm_e2)?;
            mlx_gen::nn::gated_tanh(
                &enc,
                &unsqueeze1(&e_gate_mlp)?,
                &rms_weightless(&ff_e, eps)?,
            )?
        } else {
            enc.clone()
        };

        Ok((hidden, enc))
    }
}

// ---------------------------------------------------------------------- time embedding

/// `MochiAttentionPool` — a single learned query (the masked-mean "class" token) attends over the raw
/// T5 tokens to pool them into one `[B, output_dim]` conditioning vector.
#[derive(Clone)]
struct AttentionPool {
    to_kv_w: Array,
    to_kv_b: Array,
    to_q_w: Array,
    to_q_b: Array,
    to_out_w: Array,
    to_out_b: Array,
    num_heads: usize,
    embed_dim: usize,
}

impl AttentionPool {
    fn from_weights(w: &Weights, prefix: &str, num_heads: usize, dtype: Dtype) -> Result<Self> {
        let g =
            |name: &str| -> Result<Array> { Ok(w.require(&join(prefix, name))?.as_dtype(dtype)?) };
        let to_kv_w = g("to_kv.weight")?;
        let embed_dim = to_kv_w.shape()[1] as usize; // to_kv: [2·embed, embed]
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

    /// `x [B, L, D]`, `mask [B, L]` (0/1) → pooled `[B, output_dim]`. The masked-mean pooling stays f32
    /// (a small precision-sensitive reduction over the raw T5 tokens); the kv/q/o projections + SDPA run
    /// at the compute dtype `cd` (bf16 in production, f32 in parity).
    fn forward(&self, x: &Array, mask: &Array) -> Result<Array> {
        let sh = x.shape();
        let (b, l, d) = (sh[0], sh[1], sh[2]);
        let head_dim = self.embed_dim / self.num_heads;
        let cd = self.to_kv_w.dtype();

        // pool_tokens: weighted mean over valid tokens → the query "class" token (f32).
        let m = mask.as_dtype(Dtype::Float32)?.reshape(&[b, l, 1])?;
        let denom = maximum(&sum_axis(&m, 1, true)?, Array::from_f32(1.0))?; // [B,1,1] clamp≥1
        let mnorm = mlx_rs::ops::divide(&m, &denom)?;
        let x_pool = sum_axis(&multiply(&x.as_dtype(Dtype::Float32)?, &mnorm)?, 1, true)?; // [B, 1, D]

        // Concat pooled + tokens; KV over all, Q from the pooled token only (cast in at the matmul).
        let xcat = concatenate_axis(&[&x_pool, &x.as_dtype(Dtype::Float32)?], 1)?; // [B, 1+L, D]
        let kv = linear_b(&xcat.as_dtype(cd)?, &self.to_kv_w, &self.to_kv_b)?; // [B, 1+L, 2D]
        let q = linear_b(
            &x_pool.reshape(&[b, d])?.as_dtype(cd)?,
            &self.to_q_w,
            &self.to_q_b,
        )?; // [B, D]

        // Heads: kv [B, 1+L, 2, H, hd] → [B, H, 2, 1+L, hd] → k, v.
        let lk = l + 1;
        let kv = kv
            .reshape(&[b, lk, 2, self.num_heads as i32, head_dim as i32])?
            .transpose_axes(&[0, 3, 2, 1, 4])?; // [B, H, 2, 1+L, hd]
        let parts = split(&kv, 2, 2)?;
        let k = parts[0].reshape(&[b, self.num_heads as i32, lk, head_dim as i32])?;
        let v = parts[1].reshape(&[b, self.num_heads as i32, lk, head_dim as i32])?;
        let q = q.reshape(&[b, self.num_heads as i32, 1, head_dim as i32])?; // [B, H, 1, hd]

        // Additive mask [B, 1, 1, 1+L] at `cd`, on-device: key 0 (pooled) always valid → 0; text keys
        // log(mask) (0 valid / −inf padded, bit-identical additive mask to the old host loop).
        let pooled_key = Array::zeros::<f32>(&[b, 1])?.as_dtype(cd)?;
        let text = log(&mask.as_dtype(cd)?)?; // [B, L]
        let attn_mask = concatenate_axis(&[&pooled_key, &text], 1)?.reshape(&[b, 1, 1, lk])?;

        let scale = 1.0f32 / (head_dim as f32).sqrt();
        let out = AttentionOp::attend_bhsd(
            &q,
            &k,
            &v,
            scale,
            AttnMask::Additive(&attn_mask),
            AttnPolicy::dense(),
        )?; // [B,H,1,hd]
        let out = out.reshape(&[b, self.embed_dim as i32])?; // squeeze(2).flatten(1,2)
        linear_b(&out.as_dtype(cd)?, &self.to_out_w, &self.to_out_b)
    }
}

/// `MochiCombinedTimestepCaptionEmbedding` — sinusoidal-timestep MLP + masked attention-pool of the
/// raw T5 tokens (summed into `temb`), plus the `caption_proj` that projects the raw T5 tokens into
/// the 1536-dim text stream. Returns `(temb [B, inner], caption [B, L, pooled])`.
#[derive(Clone)]
struct TimeEmbed {
    ts_lin1_w: Array,
    ts_lin1_b: Array,
    ts_lin2_w: Array,
    ts_lin2_b: Array,
    pooler: AttentionPool,
    caption_w: Array,
    caption_b: Array,
    time_embed_dim: usize,
}

impl TimeEmbed {
    fn from_weights(w: &Weights, prefix: &str, cfg: &MochiDitConfig, dtype: Dtype) -> Result<Self> {
        let g =
            |name: &str| -> Result<Array> { Ok(w.require(&join(prefix, name))?.as_dtype(dtype)?) };
        Ok(Self {
            ts_lin1_w: g("timestep_embedder.linear_1.weight")?,
            ts_lin1_b: g("timestep_embedder.linear_1.bias")?,
            ts_lin2_w: g("timestep_embedder.linear_2.weight")?,
            ts_lin2_b: g("timestep_embedder.linear_2.bias")?,
            // The reference builds the pooler with num_attention_heads=8.
            pooler: AttentionPool::from_weights(w, &join(prefix, "pooler"), 8, dtype)?,
            caption_w: g("caption_proj.weight")?,
            caption_b: g("caption_proj.bias")?,
            time_embed_dim: cfg.time_embed_dim,
        })
    }

    fn forward(&self, timestep: &Array, enc: &Array, enc_mask: &Array) -> Result<(Array, Array)> {
        // Timesteps(flip_sin_to_cos=True, downscale_freq_shift=0.0) → [B, time_embed_dim] (f32 sincos,
        // cast in at the matmul boundary). The MLP + caption projection run at the compute dtype.
        let cd = self.ts_lin1_w.dtype();
        let time_proj = timestep_sincos(
            &timestep.as_dtype(Dtype::Float32)?,
            self.time_embed_dim,
            10000.0,
            0.0,
        )?;
        let te = linear_b(&time_proj.as_dtype(cd)?, &self.ts_lin1_w, &self.ts_lin1_b)?;
        let te = silu(&te)?;
        let te = linear_b(&te.as_dtype(cd)?, &self.ts_lin2_w, &self.ts_lin2_b)?; // [B, inner]

        let pooled = self.pooler.forward(enc, enc_mask)?; // [B, inner]
        let caption = self.caption(enc)?; // [B, L, pooled]
        let temb = add(&te, &pooled)?;
        Ok((temb, caption))
    }

    /// `caption_proj`: raw T5 tokens `[B, L, text_embed]` → the text stream `[B, L, pooled]`, at the
    /// compute dtype.
    fn caption(&self, enc: &Array) -> Result<Array> {
        let cd = self.ts_lin1_w.dtype();
        linear_b(&enc.as_dtype(cd)?, &self.caption_w, &self.caption_b)
    }
}

/// The negative caption of an active NAG request and its resolved controls, for
/// [`MochiTransformer3DModel::forward_guided`].
#[derive(Clone, Copy)]
pub struct MochiNagText<'a> {
    /// `[B, Ln, text_embed]` raw T5 last hidden state of the negative prompt.
    pub embeds: &'a Array,
    /// `[B, Ln]` 0/1 key mask of `embeds`.
    pub mask: &'a Array,
    /// The active NAG controls (`Capabilities::resolve_nag`).
    pub config: &'a NagConfig,
}

// ---------------------------------------------------------------------- full model

/// Re-openable shard descriptor for rung-4 [`MlxBlockStack`] streaming over Mochi's
/// `transformer_blocks.{i}` without holding all blocks materialized at once (`SW-7441`).
#[derive(Clone)]
pub struct MochiBlockStream {
    dir: PathBuf,
    shard_paths: Vec<PathBuf>,
    cfg: MochiDitConfig,
    dtype: Dtype,
}

impl MochiBlockStream {
    pub fn new(dir: PathBuf, shard_paths: Vec<PathBuf>, cfg: MochiDitConfig, dtype: Dtype) -> Self {
        Self {
            dir,
            shard_paths,
            cfg,
            dtype,
        }
    }

    pub fn from_root(root: &Path, cfg: MochiDitConfig, dtype: Dtype) -> Result<Self> {
        let (dir, shard_paths) = resolve_transformer_shard_paths(root)?;
        Ok(Self::new(dir, shard_paths, cfg, dtype))
    }

    fn open(&self) -> Result<Weights> {
        Weights::from_paths(&self.shard_paths, &self.dir)
    }

    fn materialize(
        &self,
        view: &mut Weights,
        index: usize,
        attn_budget: AttentionBudget,
    ) -> Result<MochiTransformerBlock> {
        if index >= self.cfg.num_layers {
            return Err(Error::Msg(format!(
                "mochi block stream: block {index} out of range for {} layers",
                self.cfg.num_layers
            )));
        }
        let mut block = MochiTransformerBlock::from_weights(
            view,
            &format!("transformer_blocks.{index}"),
            &self.cfg,
            index == self.cfg.num_layers - 1,
            self.dtype,
        )?;
        view.materialize_accessed()?;
        view.remove_accessed();
        block.set_attention_budget(attn_budget);
        Ok(block)
    }
}

enum MochiBlocks {
    Resident(Vec<MochiTransformerBlock>),
    Streamed {
        stream: MochiBlockStream,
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
    patch_w: Array, // mlx [out, kh, kw, in]
    patch_b: Array,
    pos_frequencies: Array, // [3, heads, head_dim/2]
    time_embed: TimeEmbed,
    blocks: MochiBlocks,
    attn_budget: AttentionBudget,
    norm_out_w: Array, // [2·inner, inner]
    norm_out_b: Array,
    proj_out_w: Array, // [patch²·out_ch, inner]
    proj_out_b: Array,
    cfg: MochiDitConfig,
}

impl MochiTransformer3DModel {
    /// Build the full model from the transformer weights (see [`load_transformer_weights`]).
    pub fn from_weights(w: &Weights, cfg: &MochiDitConfig, dtype: Dtype) -> Result<Self> {
        // PatchEmbed Conv2d weight [out, in, kh, kw] → mlx NHWC [out, kh, kw, in].
        let patch_w = w
            .require("patch_embed.proj.weight")?
            .transpose_axes(&[0, 2, 3, 1])?
            .as_dtype(dtype)?;
        let blocks = (0..cfg.num_layers)
            .map(|i| {
                MochiTransformerBlock::from_weights(
                    w,
                    &format!("transformer_blocks.{i}"),
                    cfg,
                    i == cfg.num_layers - 1, // final block is context_pre_only
                    dtype,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            patch_w,
            patch_b: w.require("patch_embed.proj.bias")?.as_dtype(dtype)?,
            pos_frequencies: w.require("pos_frequencies")?.as_dtype(dtype)?,
            time_embed: TimeEmbed::from_weights(w, "time_embed", cfg, dtype)?,
            blocks: MochiBlocks::Resident(blocks),
            attn_budget: AttentionBudget::UNBOUNDED,
            norm_out_w: w.require("norm_out.linear.weight")?.as_dtype(dtype)?,
            norm_out_b: w.require("norm_out.linear.bias")?.as_dtype(dtype)?,
            proj_out_w: w.require("proj_out.weight")?.as_dtype(dtype)?,
            proj_out_b: w.require("proj_out.bias")?.as_dtype(dtype)?,
            cfg: *cfg,
        })
    }

    /// Build a deferred block-streamed `MochiTransformer3DModel`: materializes ONLY the global
    /// input/output surfaces now and streams `transformer_blocks.{i}` per window via
    /// [`MlxBlockStack`] (`SW-7441` rung 4).
    pub fn from_weights_streamed(
        w: &Weights,
        stream: MochiBlockStream,
        cfg: &MochiDitConfig,
        dtype: Dtype,
    ) -> Result<Self> {
        let patch_w = w
            .require("patch_embed.proj.weight")?
            .transpose_axes(&[0, 2, 3, 1])?
            .as_dtype(dtype)?;
        let model = Self {
            patch_w,
            patch_b: w.require("patch_embed.proj.bias")?.as_dtype(dtype)?,
            pos_frequencies: w.require("pos_frequencies")?.as_dtype(dtype)?,
            time_embed: TimeEmbed::from_weights(w, "time_embed", cfg, dtype)?,
            blocks: MochiBlocks::Streamed {
                stream,
                window_size: None,
            },
            attn_budget: AttentionBudget::UNBOUNDED,
            norm_out_w: w.require("norm_out.linear.weight")?.as_dtype(dtype)?,
            norm_out_b: w.require("norm_out.linear.bias")?.as_dtype(dtype)?,
            proj_out_w: w.require("proj_out.weight")?.as_dtype(dtype)?,
            proj_out_b: w.require("proj_out.bias")?.as_dtype(dtype)?,
            cfg: *cfg,
        };
        w.materialize_accessed()?;
        Ok(model)
    }

    /// Whether transformer blocks stream per window instead of staying resident.
    pub fn is_block_streamed(&self) -> bool {
        self.blocks.is_streamed()
    }

    /// Whether this model executes quantized weights (checking streamed block config as well as
    /// resident block config).
    pub fn is_quantized(&self) -> bool {
        match &self.blocks {
            MochiBlocks::Streamed { stream, .. } => {
                self.cfg.quantization.is_some() || stream.cfg.quantization.is_some()
            }
            MochiBlocks::Resident(_) => self.cfg.quantization.is_some(),
        }
    }

    /// Current attention score-element budget (rung 3).
    pub fn attention_budget(&self) -> AttentionBudget {
        self.attn_budget
    }

    /// Set the attention score-element budget across resident blocks and future streamed blocks.
    pub fn set_attention_budget(&mut self, budget: AttentionBudget) {
        self.attn_budget = budget;
        if let MochiBlocks::Resident(blocks) = &mut self.blocks {
            for block in blocks {
                block.set_attention_budget(budget);
            }
        }
    }

    /// Set the bounded transformer-residency window size (rung 4).
    pub fn set_transformer_window(&mut self, window: usize) -> Result<()> {
        if window == 0 {
            return Err(Error::Msg(
                "mochi: transformer window size must be at least 1".into(),
            ));
        }
        match &mut self.blocks {
            MochiBlocks::Streamed { window_size, .. } => {
                *window_size = Some(window);
                Ok(())
            }
            MochiBlocks::Resident(_) => Err(Error::Unsupported(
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
    /// [B]`, `enc_mask [B, L]` (0/1). Returns the velocity `noise_pred [B, in_ch, F, H, W]`.
    pub fn forward(
        &self,
        hidden: &Array,
        enc: &Array,
        timestep: &Array,
        enc_mask: &Array,
    ) -> Result<Array> {
        self.forward_cancellable(hidden, enc, timestep, enc_mask, &CancelFlag::new())
    }

    /// Cancellable forward driving both resident and streamed blocks through [`MlxBlockStack`].
    pub fn forward_cancellable(
        &self,
        hidden: &Array,
        enc: &Array,
        timestep: &Array,
        enc_mask: &Array,
        cancel: &CancelFlag,
    ) -> Result<Array> {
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
        hidden: &Array,
        enc: &Array,
        timestep: &Array,
        enc_mask: &Array,
        nag: Option<MochiNagText<'_>>,
        cancel: &CancelFlag,
    ) -> Result<Array> {
        let sh = hidden.shape();
        let (b, c, f, h, wd) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
        let p = self.cfg.patch_size as i32;
        let ph = h / p;
        let pw = wd / p;
        let inner = self.cfg.inner_dim() as i32;

        // Time / caption embedding (raw T5 → temb + 1536-dim text stream).
        let (temb, enc_stream) = self.time_embed.forward(timestep, enc, enc_mask)?;
        // NAG: the negative caption joins the text stream after the positive one. The pooled
        // caption in `temb` is global conditioning and stays positive-only.
        let (enc_stream, joint_text_mask, nag_layout) = match &nag {
            None => (enc_stream, enc_mask.clone(), None),
            Some(negative) => {
                let neg_stream = self.time_embed.caption(negative.embeds)?;
                let (ns, nm) = (neg_stream.shape(), negative.mask.shape());
                if ns[0] != b || nm.len() != 2 || nm[0] != b || nm[1] != ns[1] {
                    return Err(Error::Msg(format!(
                        "mochi NAG: negative caption {ns:?} / mask {nm:?} does not match batch {b}"
                    )));
                }
                let layout = gen_core_family::mochi::mochi_nag_layout(
                    (f * ph * pw) as usize,
                    enc_stream.shape()[1] as usize,
                    ns[1] as usize,
                )?;
                (
                    concatenate_axis(&[&enc_stream, &neg_stream], 1)?,
                    concatenate_axis(
                        &[
                            &enc_mask.as_dtype(Dtype::Float32)?,
                            &negative.mask.as_dtype(Dtype::Float32)?,
                        ],
                        1,
                    )?,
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
            text_rows: enc_stream.shape()[1],
            nag: guidance.is_some(),
        });

        // Patchify: [B, C, F, H, W] → [B·F, H, W, C] (NHWC) → Conv2d(patch) → [B, F·ph·pw, inner]. The
        // patch conv runs at the compute dtype (bf16 in production; f32 in parity — the weight dtype).
        let cd = self.patch_w.dtype();
        let x = hidden
            .as_dtype(cd)?
            .transpose_axes(&[0, 2, 1, 3, 4])? // [B, F, C, H, W]
            .reshape(&[b * f, c, h, wd])?
            .transpose_axes(&[0, 2, 3, 1])?; // NHWC
        let x = conv2d(&x, &self.patch_w, Some(&self.patch_b), p, 0)?; // [B·F, ph, pw, inner]
        let hs = x
            .reshape(&[b * f, ph * pw, inner])?
            .reshape(&[b, f * ph * pw, inner])?;

        // Learned 3-D RoPE over the post-patch grid.
        let rope = MochiRope::new(&self.pos_frequencies, f as usize, ph as usize, pw as usize)?;
        // Geometry and text validity are constant across all blocks, so build the additive
        // key-padding mask once per transformer forward.
        let joint_mask = build_joint_mask(&joint_text_mask, hs.shape()[1], cd)?;

        let stack = MlxBlockStack::new(self.block_stack_layout())?;
        let stack_config = BlockStackConfig::resident_default();
        let (hs, _enc_stream) = match &self.blocks {
            MochiBlocks::Resident(blocks) => {
                let mut hooks =
                    mlx_gen::step_cache::StepCachePairFirstBlockHooks::new(NoopBlockHooks);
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
            MochiBlocks::Streamed {
                stream,
                window_size,
            } => {
                // Deferred block-streamed models ALWAYS execute via `stream` even when
                // `window_size` is None (defaulting to a full-stack streaming window rather than
                // eager resident blocks).
                let window = window_size.unwrap_or(self.cfg.num_layers).max(1);
                let streamed_cfg = stack_config
                    .with_window(Some(window))
                    .with_cancel_per_block(true);
                let attn_budget = self.attn_budget;
                let mut hooks =
                    mlx_gen::step_cache::StepCachePairFirstBlockHooks::new(NoopBlockHooks);
                let (out, diag) = stack.run_streamed(
                    0,
                    &streamed_cfg,
                    cancel,
                    (hs, enc_stream),
                    &mut hooks,
                    || stream.open(),
                    |view, index| stream.materialize(view, index, attn_budget),
                    |(h_state, e_state)| mlx_gen::exec_policy::materialize_all([h_state, e_state]),
                    |block, (h_in, e_in), _kv, _ctx| {
                        block.forward_guided(&h_in, &e_in, &temb, &rope, &joint_mask, guidance)
                    },
                )?;
                BLOCK_STACK_DIAGNOSTICS.record(&diag);
                out
            }
        };

        // AdaLayerNormContinuous (layer_norm, no affine) → proj_out. The two projections run at the
        // compute dtype; the f32 residual `hs` and modulation are cast in at each matmul boundary.
        let emb = linear_b(
            &silu(&temb)?.as_dtype(self.norm_out_w.dtype())?,
            &self.norm_out_w,
            &self.norm_out_b,
        )?;
        let so = chunk_last(&emb, 2)?;
        let (scale, shift) = (&so[0], &so[1]);
        let normed = layer_norm(&hs, None, None, 1e-6)?;
        let hs = mlx_gen::nn::modulate(&normed, &unsqueeze1(scale)?, &unsqueeze1(shift)?, false)?;
        let hs = linear_b(
            &hs.as_dtype(self.proj_out_w.dtype())?,
            &self.proj_out_w,
            &self.proj_out_b,
        )?; // [B, seq, p²·out_ch]

        // Unpatchify: [B, F, ph, pw, p, p, out_ch] → [B, out_ch, F, H, W].
        let out_ch = c; // out_channels == in_channels (12)
        let hs = hs
            .reshape(&[b, f, ph, pw, p, p, out_ch])?
            .transpose_axes(&[0, 6, 1, 2, 4, 3, 5])? // [B, out_ch, F, ph, p, pw, p]
            .reshape(&[b, out_ch, f, ph * p, pw * p])?;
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
        pub(crate) batch: i32,
        pub(crate) text_rows: i32,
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

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::{abs, max as mx_max, quantize, subtract};

    fn shard(path: &Path, key: &str, value: f32) {
        let header = format!(r#"{{"{key}":{{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}}}"#);
        let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(header.as_bytes());
        bytes.extend_from_slice(&value.to_le_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    #[test]
    fn indexed_transformer_loader_confines_shards_before_load() {
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let dir = root.join("transformer");
        std::fs::create_dir(&dir).unwrap();
        shard(&dir.join("a.safetensors"), "a", 1.0);
        std::fs::create_dir(dir.join("nested")).unwrap();
        shard(&dir.join("nested/b.safetensors"), "b", 2.0);
        let index = dir.join("diffusion_pytorch_model.safetensors.index.bf16.json");
        std::fs::write(
            &index,
            r#"{"weight_map":{"a":"a.safetensors","b":"nested/b.safetensors","c":"a.safetensors"}}"#,
        )
        .unwrap();
        let weights = load_transformer_weights(root).unwrap();
        assert!(weights.keys().any(|key| key == "a"));
        assert!(weights.keys().any(|key| key == "b"));

        for name in [
            "../outside.safetensors",
            "/tmp/outside.safetensors",
            "missing.safetensors",
        ] {
            std::fs::write(
                &index,
                serde_json::json!({"weight_map":{"a":"a.safetensors","b":name}}).to_string(),
            )
            .unwrap();
            assert!(load_transformer_weights(root).is_err(), "{name}");
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = root.join("outside.safetensors");
            shard(&outside, "b", 3.0);
            symlink(&outside, dir.join("external.safetensors")).unwrap();
            std::fs::write(&index, r#"{"weight_map":{"a":"external.safetensors"}}"#).unwrap();
            assert!(load_transformer_weights(root)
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
            std::fs::write(&index, r#"{"weight_map":{"a":"pipe.safetensors"}}"#).unwrap();
            assert!(load_transformer_weights(root)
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
            assert!(load_transformer_weights(&cache_root)
                .unwrap()
                .keys()
                .any(|key| key == "a"));

            std::fs::remove_file(&index).unwrap();
            std::fs::remove_file(dir.join("external.safetensors")).unwrap();
            assert!(load_transformer_weights(root)
                .unwrap()
                .keys()
                .any(|key| key == "a"));
            assert!(std::process::Command::new("mkfifo")
                .arg(&fifo)
                .status()
                .unwrap()
                .success());
            assert!(
                load_transformer_weights(root).is_err(),
                "fallback must reject FIFO before loading"
            );
        }
    }

    /// Weightless packer round-trip: quantize a synthetic bf16 Linear, consume it through
    /// [`MochiLinear::load`] (the `.scales` probe), and check the packed forward is finite,
    /// deterministic, and a bounded perturbation of the dense forward. No golden / real weights — the
    /// CI-green counterpart to the fixture bit-exact gate (`tests/quant_parity.rs`).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn packed_linear_round_trip_matches_dense_within_quant_error() {
        // `[out, in]` weight (in divisible by group 64) + f32 activations, the Mochi compute regime.
        let (out_f, in_f, b) = (128i32, 256i32, 5i32);
        let w = rnd(&[out_f, in_f], 7).as_dtype(Dtype::Bfloat16).unwrap();
        let x = rnd(&[b, in_f], 8); // f32

        let dense = MochiLinear::Dense {
            w: w.as_dtype(Dtype::Float32).unwrap(),
            b: None,
        };
        let y_dense = dense.forward(&x).unwrap();

        for bits in [4, 8] {
            let (wq, scales, biases) = quantize(&w, 64, bits).unwrap();
            let mut packed = Weights::empty();
            packed.insert("slice.weight".to_string(), wq);
            packed.insert("slice.scales".to_string(), scales);
            packed.insert("slice.biases".to_string(), biases);
            let quant = Some(MochiQuant { bits, group: 64 });
            let lin = MochiLinear::load(&packed, "slice", false, quant, Dtype::Float32).unwrap();
            assert!(
                matches!(lin, MochiLinear::Quant { .. }),
                "scales ⇒ quantized"
            );

            let y = lin.forward(&x).unwrap();
            assert_eq!(y.shape(), y_dense.shape());
            assert!(y.as_slice::<f32>().iter().all(|v| v.is_finite()));

            // Determinism.
            let y2 = lin.forward(&x).unwrap();
            let ddet = mx_max(mlx_rs::ops::abs(subtract(&y, &y2).unwrap()).unwrap(), None)
                .unwrap()
                .item::<f32>();
            assert_eq!(ddet, 0.0, "packed forward is deterministic");

            // Bounded quant perturbation vs dense (relative). Q8 tighter than Q4; both far below a
            // structural break.
            let num = mx_max(
                mlx_rs::ops::abs(subtract(&y, &y_dense).unwrap()).unwrap(),
                None,
            )
            .unwrap()
            .item::<f32>();
            let den = mx_max(mlx_rs::ops::abs(&y_dense).unwrap(), None)
                .unwrap()
                .item::<f32>()
                .max(1e-6);
            let rel = num / den;
            let bound = if bits == 4 { 0.5 } else { 0.2 };
            assert!(
                rel < bound,
                "Q{bits} round-trip rel {rel:.3e} exceeds {bound}"
            );
        }
        crate::model_inference_device::record_model_inference_device();
        println!("\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::packed_linear_round_trip_matches_dense_within_quant_error");
    }

    /// Deterministic small "random" fill, bounded so the block stays well-conditioned.
    fn rnd(shape: &[i32], seed: u64) -> Array {
        let n: i32 = shape.iter().product();
        let data: Vec<f32> = (0..n)
            .map(|i| {
                (((i as u64).wrapping_mul(2_654_435_761).wrapping_add(seed)) as f32 * 1e-6).sin()
                    * 0.05
            })
            .collect();
        Array::from_slice(&data, shape)
    }

    /// A tiny DiT config: 2 heads × 8 head-dim → inner 16, pooled 8. GroupNorm-free, so any sizes work.
    fn tiny_cfg() -> MochiDitConfig {
        MochiDitConfig {
            patch_size: 2,
            num_heads: 2,
            head_dim: 8,
            num_layers: 1,
            pooled_dim: 8,
            in_channels: 12,
            text_embed_dim: 4096,
            time_embed_dim: 256,
            eps: 1e-6,
            quantization: None,
        }
    }

    /// Build a synthetic weight set for one non-final block of `tiny_cfg`.
    fn tiny_block_weights(cfg: &MochiDitConfig, prefix: &str) -> Weights {
        let inner = cfg.inner_dim() as i32; // 16
        let pooled = cfg.pooled_dim as i32; // 8
        let hd = cfg.head_dim as i32; // 8
        let ff_inner = ((4 * cfg.inner_dim() * 2) / 3) as i32;
        let ff_ctx_inner = ((4 * cfg.pooled_dim * 2) / 3) as i32;
        let mut w = Weights::empty();
        let mut put = |k: String, a: Array| w.insert(k, a);
        let p = |s: &str| format!("{prefix}.{s}");
        put(p("norm1.linear.weight"), rnd(&[4 * inner, inner], 1));
        put(p("norm1.linear.bias"), rnd(&[4 * inner], 2));
        put(
            p("norm1_context.linear.weight"),
            rnd(&[4 * pooled, inner], 3),
        );
        put(p("norm1_context.linear.bias"), rnd(&[4 * pooled], 4));
        put(p("attn1.to_q.weight"), rnd(&[inner, inner], 5));
        put(p("attn1.to_k.weight"), rnd(&[inner, inner], 6));
        put(p("attn1.to_v.weight"), rnd(&[inner, inner], 7));
        put(p("attn1.add_q_proj.weight"), rnd(&[inner, pooled], 8));
        put(p("attn1.add_k_proj.weight"), rnd(&[inner, pooled], 9));
        put(p("attn1.add_v_proj.weight"), rnd(&[inner, pooled], 10));
        put(p("attn1.norm_q.weight"), rnd(&[hd], 11));
        put(p("attn1.norm_k.weight"), rnd(&[hd], 12));
        put(p("attn1.norm_added_q.weight"), rnd(&[hd], 13));
        put(p("attn1.norm_added_k.weight"), rnd(&[hd], 14));
        put(p("attn1.to_out.0.weight"), rnd(&[inner, inner], 15));
        put(p("attn1.to_out.0.bias"), rnd(&[inner], 16));
        put(p("attn1.to_add_out.weight"), rnd(&[pooled, inner], 17));
        put(p("attn1.to_add_out.bias"), rnd(&[pooled], 18));
        put(p("ff.net.0.proj.weight"), rnd(&[2 * ff_inner, inner], 19));
        put(p("ff.net.2.weight"), rnd(&[inner, ff_inner], 20));
        put(
            p("ff_context.net.0.proj.weight"),
            rnd(&[2 * ff_ctx_inner, pooled], 21),
        );
        put(
            p("ff_context.net.2.weight"),
            rnd(&[pooled, ff_ctx_inner], 22),
        );
        w
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn block_forward_shapes_and_determinism() {
        let cfg = tiny_cfg();
        let w = tiny_block_weights(&cfg, "transformer_blocks.0");
        let block = MochiTransformerBlock::from_weights(
            &w,
            "transformer_blocks.0",
            &cfg,
            false,
            Dtype::Float32,
        )
        .unwrap();

        // 1 frame × 2 × 2 = 4 visual tokens, 3 text tokens (2 valid, 1 pad), inner 16, pooled 8.
        let hidden = rnd(&[1, 4, 16], 100);
        let enc = rnd(&[1, 3, 8], 101);
        let temb = rnd(&[1, 16], 102);
        let enc_mask = Array::from_slice(&[1.0f32, 1.0, 0.0], &[1, 3]);
        let joint_mask = build_joint_mask(&enc_mask, 4, Dtype::Float32).unwrap();
        let pf = rnd(&[3, 2, 4], 103); // [3, heads, head_dim/2]
        let rope = MochiRope::new(&pf, 1, 2, 2).unwrap();

        let (h1, e1) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        assert_eq!(h1.shape(), &[1, 4, 16]);
        assert_eq!(e1.shape(), &[1, 3, 8]);

        // Determinism.
        let (h2, e2) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        let close = |a: &Array, b: &Array| {
            mlx_rs::ops::max(mlx_rs::ops::abs(subtract(a, b).unwrap()).unwrap(), None)
                .unwrap()
                .item::<f32>()
                < 1e-6
        };
        assert!(close(&h1, &h2));
        assert!(close(&e1, &e2));
        assert!(h1.as_slice::<f32>().iter().all(|x| x.is_finite()));
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::block_forward_shapes_and_determinism");
    }

    /// A tiny full-model config: 2 heads × 8 head-dim → inner 16, pooled 8, 4 latent channels, 2
    /// layers (so block 0 is normal and block 1 is `context_pre_only`).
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
            quantization: None,
        }
    }

    /// Merge `src`'s tensors into `dst`.
    fn merge(dst: &mut Weights, src: Weights) {
        let keys: Vec<String> = src.keys().map(String::from).collect();
        for k in keys {
            if let Some(t) = src.get(&k) {
                dst.insert(k, t.clone());
            }
        }
    }

    fn tiny_full_weights(cfg: &MochiDitConfig) -> Weights {
        let inner = cfg.inner_dim() as i32; // 16
        let pooled = cfg.pooled_dim as i32; // 8
        let te = cfg.text_embed_dim as i32; // 16
        let ted = cfg.time_embed_dim as i32; // 8
        let in_ch = cfg.in_channels as i32; // 4
        let half = (cfg.head_dim / 2) as i32; // 4
        let out_dims = (cfg.patch_size * cfg.patch_size * cfg.in_channels) as i32; // 16

        let mut w = Weights::empty();
        w.insert("patch_embed.proj.weight", rnd(&[inner, in_ch, 2, 2], 200));
        w.insert("patch_embed.proj.bias", rnd(&[inner], 201));
        w.insert(
            "pos_frequencies",
            rnd(&[3, cfg.num_heads as i32, half], 202),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_1.weight",
            rnd(&[inner, ted], 203),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_1.bias",
            rnd(&[inner], 204),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_2.weight",
            rnd(&[inner, inner], 205),
        );
        w.insert(
            "time_embed.timestep_embedder.linear_2.bias",
            rnd(&[inner], 206),
        );
        w.insert("time_embed.pooler.to_kv.weight", rnd(&[2 * te, te], 207));
        w.insert("time_embed.pooler.to_kv.bias", rnd(&[2 * te], 208));
        w.insert("time_embed.pooler.to_q.weight", rnd(&[te, te], 209));
        w.insert("time_embed.pooler.to_q.bias", rnd(&[te], 210));
        w.insert("time_embed.pooler.to_out.weight", rnd(&[inner, te], 211));
        w.insert("time_embed.pooler.to_out.bias", rnd(&[inner], 212));
        w.insert("time_embed.caption_proj.weight", rnd(&[pooled, te], 213));
        w.insert("time_embed.caption_proj.bias", rnd(&[pooled], 214));
        w.insert("norm_out.linear.weight", rnd(&[2 * inner, inner], 215));
        w.insert("norm_out.linear.bias", rnd(&[2 * inner], 216));
        w.insert("proj_out.weight", rnd(&[out_dims, inner], 217));
        w.insert("proj_out.bias", rnd(&[out_dims], 218));

        merge(&mut w, tiny_block_weights(cfg, "transformer_blocks.0"));
        merge(&mut w, tiny_block_weights(cfg, "transformer_blocks.1"));
        // Block 1 is the final context_pre_only block → needs norm1_context.linear_1.
        w.insert(
            "transformer_blocks.1.norm1_context.linear_1.weight",
            rnd(&[pooled, inner], 219),
        );
        w.insert(
            "transformer_blocks.1.norm1_context.linear_1.bias",
            rnd(&[pooled], 220),
        );
        w
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn full_model_forward_shapes_and_determinism() {
        let cfg = tiny_full_cfg();
        let w = tiny_full_weights(&cfg);
        let model = MochiTransformer3DModel::from_weights(&w, &cfg, Dtype::Float32).unwrap();

        // [B=2, C=4, F=1, H=4, W=4] latent, 3 text tokens (2 valid), timestep per batch element.
        let hidden = rnd(&[2, 4, 1, 4, 4], 300);
        let enc = rnd(&[2, 3, 16], 301);
        let timestep = Array::from_slice(&[0.0f32, 25.0], &[2]);
        let enc_mask = Array::from_slice(&[1.0f32, 1.0, 0.0, 1.0, 0.0, 0.0], &[2, 3]);

        let out = model.forward(&hidden, &enc, &timestep, &enc_mask).unwrap();
        assert_eq!(
            out.shape(),
            &[2, 4, 1, 4, 4],
            "noise_pred matches latent shape"
        );
        assert!(out.as_slice::<f32>().iter().all(|x| x.is_finite()));

        let out2 = model.forward(&hidden, &enc, &timestep, &enc_mask).unwrap();
        let d = mlx_rs::ops::max(
            mlx_rs::ops::abs(subtract(&out, &out2).unwrap()).unwrap(),
            None,
        )
        .unwrap()
        .item::<f32>();
        assert_eq!(d, 0.0, "forward is deterministic");
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::full_model_forward_shapes_and_determinism");
    }

    /// The **bf16 production path** must run end-to-end and track the f32 truth. This is the guard for
    /// the mixed-precision cast discipline (residual/norm/RoPE f32; matmul/conv/SDPA operands at the
    /// compute dtype): a *missed* cast leaves an f32 activation feeding a bf16 weight, and MLX's matmul
    /// rejects the mismatch — so a forward that merely *completes* at `Dtype::Bfloat16` proves every
    /// matmul/SDPA/conv boundary lines up. It must also stay finite (no NaN from the `log`-built mask or
    /// a bad reduction) and stay a bounded rounding of the f32 velocity field (not a structural break).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn full_model_forward_bf16_runs_and_tracks_f32() {
        let cfg = tiny_full_cfg();
        let w = tiny_full_weights(&cfg);
        let model_f32 = MochiTransformer3DModel::from_weights(&w, &cfg, Dtype::Float32).unwrap();
        let model_bf16 = MochiTransformer3DModel::from_weights(&w, &cfg, Dtype::Bfloat16).unwrap();

        let hidden = rnd(&[2, 4, 1, 4, 4], 300);
        let enc = rnd(&[2, 3, 16], 301);
        let timestep = Array::from_slice(&[0.0f32, 25.0], &[2]);
        let enc_mask = Array::from_slice(&[1.0f32, 1.0, 0.0, 1.0, 0.0, 0.0], &[2, 3]);

        let out_f32 = model_f32
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        // The bf16 forward must complete (every matmul operand dtype lines up) and stay finite.
        let out_bf16 = model_bf16
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        assert_eq!(out_bf16.dtype(), Dtype::Bfloat16, "bf16 path stays bf16");
        let out_bf16 = out_bf16.as_dtype(Dtype::Float32).unwrap();
        assert_eq!(out_bf16.shape(), out_f32.shape());
        assert!(
            out_bf16.as_slice::<f32>().iter().all(|x| x.is_finite()),
            "bf16 forward produced a non-finite value"
        );

        // bf16 tracks f32 within a bounded relative error — the same velocity field, not bit-exact.
        let num = mx_max(abs(subtract(&out_bf16, &out_f32).unwrap()).unwrap(), None)
            .unwrap()
            .item::<f32>();
        let den = mx_max(abs(&out_f32).unwrap(), None)
            .unwrap()
            .item::<f32>()
            .max(1e-6);
        let rel = num / den;
        assert!(
            rel < 0.2,
            "bf16 vs f32 rel {rel:.3e} exceeds 0.2 — structural divergence"
        );
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::full_model_forward_bf16_runs_and_tracks_f32");
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn context_pre_only_block_returns_enc_unchanged() {
        // The final block drops the text output path: enc must be returned identical to the input.
        let cfg = tiny_cfg();
        let mut w = tiny_block_weights(&cfg, "transformer_blocks.0");
        // Swap in the continuous norm1_context + drop the text-only weights for a final block.
        let inner = cfg.inner_dim() as i32;
        let pooled = cfg.pooled_dim as i32;
        w.remove("transformer_blocks.0.norm1_context.linear.weight");
        w.remove("transformer_blocks.0.norm1_context.linear.bias");
        w.insert(
            "transformer_blocks.0.norm1_context.linear_1.weight".to_string(),
            rnd(&[pooled, inner], 30),
        );
        w.insert(
            "transformer_blocks.0.norm1_context.linear_1.bias".to_string(),
            rnd(&[pooled], 31),
        );
        let block = MochiTransformerBlock::from_weights(
            &w,
            "transformer_blocks.0",
            &cfg,
            true,
            Dtype::Float32,
        )
        .unwrap();
        let hidden = rnd(&[1, 4, 16], 100);
        let enc = rnd(&[1, 3, 8], 101);
        let temb = rnd(&[1, 16], 102);
        let enc_mask = Array::from_slice(&[1.0f32, 1.0, 0.0], &[1, 3]);
        let joint_mask = build_joint_mask(&enc_mask, 4, Dtype::Float32).unwrap();
        let pf = rnd(&[3, 2, 4], 103);
        let rope = MochiRope::new(&pf, 1, 2, 2).unwrap();
        let (h, e) = block
            .forward(&hidden, &enc, &temb, &rope, &joint_mask)
            .unwrap();
        assert_eq!(h.shape(), &[1, 4, 16]);
        // enc is bit-identical to the input (no context update on the final block).
        let same = mlx_rs::ops::max(mlx_rs::ops::abs(subtract(&e, &enc).unwrap()).unwrap(), None)
            .unwrap()
            .item::<f32>();
        assert_eq!(same, 0.0);
        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::context_pre_only_block_returns_enc_unchanged");
    }

    /// Tiny synthetic resident-vs-optimized parity proof (`SW-7441` AC2): compares resident
    /// unbounded AsymmDiT against deferred `MlxBlockStack` block streaming (window=1 AND
    /// default `window=None` deferred streaming) + chunked attention (`AttentionOp`), and
    /// verifies `is_quantized()` on deferred block streams.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn resident_vs_optimized_s_d_a_t_parity() {
        let cfg = tiny_full_cfg();
        let w = tiny_full_weights(&cfg);

        // Write synthetic weights to a real safetensors shard so `MochiBlockStream` re-opens a
        // real file through the production loader path.
        let dir = tempfile::tempdir().unwrap();
        let transformer_dir = dir.path().join("transformer");
        std::fs::create_dir_all(&transformer_dir).unwrap();
        let shard_path = transformer_dir.join("model.safetensors");
        let map: std::collections::HashMap<String, Array> = w
            .keys()
            .map(|k| (k.to_owned(), w.require(k).unwrap().clone()))
            .collect();
        Array::save_safetensors(map, None, &shard_path).unwrap();

        let resident = MochiTransformer3DModel::from_weights(&w, &cfg, Dtype::Float32).unwrap();
        assert!(!resident.is_block_streamed());

        let stream = MochiBlockStream::from_root(dir.path(), cfg, Dtype::Float32).unwrap();
        let w_stream = load_transformer_weights(dir.path()).unwrap();
        let mut optimized = MochiTransformer3DModel::from_weights_streamed(
            &w_stream,
            stream.clone(),
            &cfg,
            Dtype::Float32,
        )
        .unwrap();
        assert!(optimized.is_block_streamed());
        assert!(!optimized.is_quantized());

        let hidden = rnd(&[2, 4, 1, 4, 4], 300);
        let enc = rnd(&[2, 3, 16], 301);
        let timestep = Array::from_slice(&[0.0f32, 25.0], &[2]);
        let enc_mask = Array::from_slice(&[1.0f32, 1.0, 0.0, 1.0, 0.0, 0.0], &[2, 3]);

        let out_res = resident
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();

        // 1. Default `transformer_window = None` on a deferred block-streamed model MUST still
        //    stream through `MlxBlockStack` (never fall back to uninitialized/eager resident blocks).
        reset_block_stack_diagnostics();
        let out_default_stream = optimized
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        let default_diag = block_stack_diagnostics();
        assert_eq!(default_diag.windows_opened, 1);
        assert_eq!(default_diag.blocks_materialized, cfg.num_layers as u64);
        let default_diff = mx_max(
            abs(subtract(&out_res, &out_default_stream).unwrap()).unwrap(),
            None,
        )
        .unwrap()
        .item::<f32>();
        assert!(
            default_diff < 1e-5,
            "deferred default-window Mochi parity diff={default_diff:.3e}"
        );

        // 2. Explicit window=1 + chunked attention parity.
        let budget = AttentionBudget::from_score_elements(16, true);
        let mut resident_budgeted =
            MochiTransformer3DModel::from_weights(&w, &cfg, Dtype::Float32).unwrap();
        resident_budgeted.set_attention_budget(budget);
        let out_res_budgeted = resident_budgeted
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();

        optimized.set_transformer_window(1).unwrap();
        optimized.set_attention_budget(budget);
        reset_block_stack_diagnostics();
        let out_opt = optimized
            .forward(&hidden, &enc, &timestep, &enc_mask)
            .unwrap();
        let diag = block_stack_diagnostics();
        assert_eq!(diag.windows_opened, cfg.num_layers as u64);
        assert_eq!(diag.blocks_materialized, cfg.num_layers as u64);

        // Streamed(window=1) + budget must match resident + same budget to machine precision.
        let comp_diff = mx_max(
            abs(subtract(&out_res_budgeted, &out_opt).unwrap()).unwrap(),
            None,
        )
        .unwrap()
        .item::<f32>();
        assert!(
            comp_diff < 1e-5,
            "streamed+budget vs resident+budget MLX Mochi DiT diff={comp_diff:.3e}"
        );

        // Against unbounded resident, query-row chunking selects a different Metal SDPA
        // specialization (see `mlx_gen::attention::PRODUCTION_TOLERANCE = 2e-3`).
        let max_diff = mx_max(abs(subtract(&out_res, &out_opt).unwrap()).unwrap(), None)
            .unwrap()
            .item::<f32>();
        assert!(
            max_diff < 5e-4,
            "resident vs S+D+A+T optimized MLX Mochi DiT max_diff={max_diff:.3e}"
        );

        // 3. `is_quantized()` reflects quantized stream metadata even on a deferred stream.
        let mut q_cfg = cfg;
        q_cfg.quantization = Some(MochiQuant { bits: 4, group: 64 });
        let q_stream =
            MochiBlockStream::new(transformer_dir, vec![shard_path], q_cfg, Dtype::Float32);
        let q_model = MochiTransformer3DModel::from_weights_streamed(
            &w_stream,
            q_stream,
            &cfg,
            Dtype::Float32,
        )
        .unwrap();
        assert!(q_model.is_quantized());

        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::resident_vs_optimized_s_d_a_t_parity");
    }

    fn nag_config() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        mx_max(abs(subtract(a, b).unwrap()).unwrap(), None)
            .unwrap()
            .item::<f32>()
    }

    /// `rnd` scaled to unit amplitude, with the seed spread so distinct seeds give distinct fills
    /// (`rnd` only shifts its phase by `seed * 1e-6`).
    fn unit(shape: &[i32], seed: u64) -> Array {
        mlx_rs::ops::multiply(rnd(shape, seed * 1_000_003_000), Array::from_f32(20.0)).unwrap()
    }

    /// SW-7522 proof: under NAG one AsymmDiT block carries `[positive | negative]` captions through
    /// its text stream and guides only the video rows. Each caption row is its own branch's plain
    /// block result (positive caption: the NAG-off block; negative caption: the block run with the
    /// negative caption), the video rows differ from the positive result, and identical captions
    /// leave the video rows at the positive result.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn nag_block_guides_only_video_rows() {
        let cfg = tiny_cfg();
        let small = tiny_block_weights(&cfg, "transformer_blocks.0");
        // Unit-scale weights and activations, so the two captions attend measurably differently.
        let mut w = Weights::empty();
        let keys: Vec<String> = small.keys().map(String::from).collect();
        for k in keys {
            let scaled =
                mlx_rs::ops::multiply(small.require(&k).unwrap(), Array::from_f32(20.0)).unwrap();
            w.insert(k, scaled);
        }
        let block = MochiTransformerBlock::from_weights(
            &w,
            "transformer_blocks.0",
            &cfg,
            false,
            Dtype::Float32,
        )
        .unwrap();

        // 4 video tokens; a 3-token positive caption (one pad) and a 2-token negative caption.
        let hidden = unit(&[1, 4, 16], 100);
        let temb = unit(&[1, 16], 102);
        let positive = unit(&[1, 3, 8], 101);
        let negative = unit(&[1, 2, 8], 104);
        let positive_mask = Array::from_slice(&[1.0f32, 1.0, 0.0], &[1, 3]);
        let negative_mask = Array::from_slice(&[1.0f32, 1.0], &[1, 2]);
        let pf = rnd(&[3, 2, 4], 103);
        let rope = MochiRope::new(&pf, 1, 2, 2).unwrap();
        let plain = |text: &Array, mask: &Array| {
            block
                .forward(
                    &hidden,
                    text,
                    &temb,
                    &rope,
                    &build_joint_mask(mask, 4, Dtype::Float32).unwrap(),
                )
                .unwrap()
        };
        let config = nag_config();
        let guided = |neg: &Array, neg_mask: &Array| {
            let layout =
                gen_core_family::mochi::mochi_nag_layout(4, 3, neg.shape()[1] as usize).unwrap();
            let text = concatenate_axis(&[&positive, neg], 1).unwrap();
            let mask = concatenate_axis(&[&positive_mask, neg_mask], 1).unwrap();
            block
                .forward_guided(
                    &hidden,
                    &text,
                    &temb,
                    &rope,
                    &build_joint_mask(&mask, 4, Dtype::Float32).unwrap(),
                    Some(AttnNag {
                        layout: &layout,
                        config: &config,
                    }),
                )
                .unwrap()
        };
        let rows = |x: &Array, start: i32, len: i32| {
            let idx = Array::from_slice(&(start..start + len).collect::<Vec<i32>>(), &[len]);
            x.take_axis(&idx, 1).unwrap()
        };

        let (h_pos, e_pos) = plain(&positive, &positive_mask);
        let (_, e_neg) = plain(&negative, &negative_mask);
        let (h_nag, e_nag) = guided(&negative, &negative_mask);
        assert_eq!(h_nag.shape(), &[1, 4, 16]);
        assert_eq!(e_nag.shape(), &[1, 5, 8]);
        assert!(h_nag.as_slice::<f32>().iter().all(|x| x.is_finite()));
        assert!(e_nag.as_slice::<f32>().iter().all(|x| x.is_finite()));
        let positive_rows = max_diff(&rows(&e_nag, 0, 3), &e_pos);
        let negative_rows = max_diff(&rows(&e_nag, 3, 2), &e_neg);
        let branches = max_diff(&rows(&e_pos, 0, 2), &e_neg);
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
        assert!(max_diff(&rows(&e_same, 0, 3), &e_pos) < 1e-4);

        crate::model_inference_device::record_model_inference_device();
        println!(
            "MODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_block_guides_only_video_rows"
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
        use gen_core_family::mochi::{MochiEuler, MOCHI_SHIFT};
        use mlx_gen::gen_core::{FeatureParams, GenerationRequest};

        let cfg = tiny_full_cfg();
        let model =
            MochiTransformer3DModel::from_weights(&tiny_full_weights(&cfg), &cfg, Dtype::Float32)
                .unwrap();
        let caps = crate::descriptor().capabilities;
        let init = rnd(&[1, 4, 1, 4, 4], 300);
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
            // The NAG negative is shorter and differently padded than the positive, so a text
            // stream or key mask assembled in the wrong order, or from the wrong caption, cannot
            // line up.
            let seed = prompt.bytes().map(u64::from).sum::<u64>();
            let mask: &[f32] = if prompt == "blurry" {
                &[1.0, 0.0]
            } else {
                &[1.0, 1.0, 0.0]
            };
            let rows = mask.len() as i32;
            Ok(MochiTextConditioning {
                prompt_embeds: unit(&[1, rows, 16], seed),
                prompt_attention_mask: Array::from_slice(mask, &[1, rows]),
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
                MOCHI_SHIFT,
                &CancelFlag::new(),
                &mut |_| {},
            )
            .unwrap();
            (prompts, latents)
        };

        let (off_prompts, off) = run(&request(None));
        assert_eq!(off_prompts, ["kitten", "cfg negative"]);
        for (phi, alpha) in [(0.0, 0.25), (4.0, 0.0)] {
            let (prompts, bypass) = run(&request(Some(NagConfig {
                phi,
                alpha,
                ..nag_config()
            })));
            assert_eq!(prompts, off_prompts, "phi {phi} alpha {alpha}");
            assert_eq!(
                max_diff(&bypass, &off),
                0.0,
                "phi {phi} alpha {alpha} is bit-identical to NAG off"
            );
        }

        let config = nag_config();
        forward_log::take();
        let (nag_prompts, guided) = run(&request(Some(config.clone())));
        assert_eq!(nag_prompts, ["kitten", "blurry"]);
        assert!(max_diff(&guided, &off) > 1e-5, "NAG moves the trajectory");
        // Exactly one transformer forward per step: batch 1, NAG-guided, over the positive (3) and
        // negative (2) caption rows; no CFG batch-2 forward and no extra negative forward.
        let one_pass = forward_log::ForwardRecord {
            batch: 1,
            text_rows: 3 + 2,
            nag: true,
        };
        assert_eq!(forward_log::take(), vec![one_pass; sigmas.len() - 1]);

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
        let by_hand_forward = |hidden: &Array,
                               timestep: &Array,
                               pos: &MochiTextConditioning,
                               neg: &MochiTextConditioning|
         -> Result<Array> {
            let sh = hidden.shape();
            let (b, c, f, h, wd) = (sh[0], sh[1], sh[2], sh[3], sh[4]);
            let p = cfg.patch_size as i32;
            let (ph, pw, inner) = (h / p, wd / p, cfg.inner_dim() as i32);
            let (temb, pos_stream) = model.time_embed.forward(
                timestep,
                &pos.prompt_embeds,
                &pos.prompt_attention_mask,
            )?;
            let neg_stream = model.time_embed.caption(&neg.prompt_embeds)?;
            let layout = gen_core_family::mochi::mochi_nag_layout(
                (f * ph * pw) as usize,
                pos_stream.shape()[1] as usize,
                neg_stream.shape()[1] as usize,
            )?;
            let mut text = concatenate_axis(&[&pos_stream, &neg_stream], 1)?;
            let mask =
                concatenate_axis(&[&pos.prompt_attention_mask, &neg.prompt_attention_mask], 1)?;
            let cd = model.patch_w.dtype();
            let x = hidden
                .as_dtype(cd)?
                .transpose_axes(&[0, 2, 1, 3, 4])?
                .reshape(&[b * f, c, h, wd])?
                .transpose_axes(&[0, 2, 3, 1])?;
            let x = conv2d(&x, &model.patch_w, Some(&model.patch_b), p, 0)?;
            let mut hs = x
                .reshape(&[b * f, ph * pw, inner])?
                .reshape(&[b, f * ph * pw, inner])?;
            let rope =
                MochiRope::new(&model.pos_frequencies, f as usize, ph as usize, pw as usize)?;
            let joint_mask = build_joint_mask(&mask, hs.shape()[1], cd)?;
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
            let emb = linear_b(
                &silu(&temb)?.as_dtype(model.norm_out_w.dtype())?,
                &model.norm_out_w,
                &model.norm_out_b,
            )?;
            let so = chunk_last(&emb, 2)?;
            let normed = layer_norm(&hs, None, None, 1e-6)?;
            let hs =
                mlx_gen::nn::modulate(&normed, &unsqueeze1(&so[0])?, &unsqueeze1(&so[1])?, false)?;
            let hs = linear_b(
                &hs.as_dtype(model.proj_out_w.dtype())?,
                &model.proj_out_w,
                &model.proj_out_b,
            )?;
            Ok(hs
                .reshape(&[b, f, ph, pw, p, p, c])?
                .transpose_axes(&[0, 6, 1, 2, 4, 3, 5])?
                .reshape(&[b, c, f, ph * p, pw * p])?)
        };

        // One forward: the model's NAG wiring is the by-hand one bit for bit; swapping the captions
        // moves it; a negative equal to the positive is the unguided batch-1 forward.
        let timestep = Array::from_slice(&[500.0f32], &[1]);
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
        let mut latents = init.clone();
        MochiEuler::run(
            &sigmas,
            &cancel,
            |step, t| -> Result<()> {
                let velocity = by_hand_forward(
                    &latents,
                    &Array::from_slice(&[t], &[1]),
                    &positive,
                    &negative,
                )?;
                latents = crate::scheduler::advance(step, &velocity, &latents)?;
                Ok(())
            },
            &mut |_| {},
        )
        .unwrap();
        assert_eq!(max_diff(&guided, &latents), 0.0, "one guided pass per step");

        crate::model_inference_device::record_model_inference_device();
        println!("MODEL_INFERENCE_BODY_COMPLETED transformer::tests::nag_denoise_is_one_guided_pass_and_zero_controls_are_nag_off");
    }
}
