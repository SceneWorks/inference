//! LTX-2.3 **AudioVideo DiT** (`AVTransformer3DModel`) — port of mlx-gen-ltx `transformer.rs`
//! (`AvDiT`). Each stream: patchify_proj (128→4096) → adaLN-single (timestep→9·dim) + prompt-adaLN
//! (→2·dim) → 48 gated blocks → affine-false LayerNorm output head + 2-row scale-shift → proj_out
//! (→128) velocity.
//!
//! Per-block (gated 9-row `scale_shift_table` + adaLN-single timestep; rows `shift,scale,gate` ×
//! {MSA 0:3, FF 3:6, text-cross-attn 6:9}): MSA self-attn (q/k RMSNorm over full inner, split 3-D
//! RoPE, **2·sigmoid** per-head gate) → prompt-modulated text cross-attn (no RoPE) → tanh-gelu FFN,
//! each adaLN-modulated (`x·(1+scale)+shift`) and gated (`x + out·gate`). Our checkpoint is dense
//! bf16; the whole forward runs bf16, with attention/norms/layernorm computed in f32 for fidelity.

use std::sync::atomic::{AtomicU64, Ordering};

use candle_gen::block_window::BlockPlan;
use candle_gen::candle_core::{DType, Device, DeviceLocation, Result, Tensor, TensorId, D};
use candle_gen::candle_nn::{ops::rms_norm, ops::sigmoid, ops::softmax_last_dim, VarBuilder};
use candle_gen::gen_core::{phase::ScaleContext, CancelFlag};

use crate::config::{AvConfig, TransformerConfig};
use crate::quant::{qlinear, QLinear, TrainingProjectionPacks};
use crate::rope::{apply_split_rope, precompute_split_freqs_nd, time_axis};
use candle_gen::train::block_swap::{
    opt_tensor_bytes, tensor_bytes, HostBlockWindow, SwappableBlock,
};
use candle_gen::train::gradient_checkpoint::Segment;
use candle_gen::train::lora::{LoraHost, LoraLinear};

/// Default PEFT suffixes for every adapted video attention projection.
pub const LTX_ATTN_TARGETS: [&str; 4] = ["to_q", "to_k", "to_v", "to_out.0"];

static NEXT_AVDIT_LOAD_ID: AtomicU64 = AtomicU64::new(1);

fn next_avdit_load_id() -> u64 {
    NEXT_AVDIT_LOAD_ID.fetch_add(1, Ordering::Relaxed)
}

/// Packed-detecting biased Linear (sc-9417): loads the MLX-packed AvDiT projection triple when a
/// `{key}.scales` sibling is present (attn `to_{q,k,v,out}` + `ff.proj_in/out` are packed in the
/// `SceneWorks/ltx-2.3-mlx` q4/q8 tiers), else the dense bf16 weight [+ bias] unchanged. Every AvDiT
/// projection carries a bias in the checkpoint.
fn linear(vb: &VarBuilder, key: &str) -> Result<QLinear> {
    qlinear(vb, key, true)
}

// `x·(1+scale)+shift` (scale/shift `[B,1|S,inner]`) is the shared composable modulate (SW-6129) for
// the one site without a norm (the prompt-modulated text context); every norm + modulate site is
// the shared fused AdaLN over its exact composable chain (`ltx_rms_adaln` / `ltx_head_adaln`).
use candle_gen::modulate::{adaln_chain, modulate, AdaLnChain};

/// `modulate(rms_noweight(x, eps), scale, shift)` — the weightless f32 RMS `x · recip(sqrt(mean(x²) +
/// eps))` cast back to `x`'s dtype, then `· (1 + scale) + shift` — as the shared fused AdaLN over that
/// exact chain (SW-6129): one launch on CUDA, the chain itself elsewhere.
fn ltx_rms_adaln(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    adaln_chain(x, &AdaLnChain::rms_recip(eps), scale, shift)
}

/// `modulate(layer_norm_noaffine(x, eps), scale, shift)` (the output head) as the shared fused AdaLN
/// over the f32 non-affine LayerNorm chain cast back (SW-6129).
fn ltx_head_adaln(x: &Tensor, eps: f64, scale: &Tensor, shift: &Tensor) -> Result<Tensor> {
    adaln_chain(x, &AdaLnChain::layer(eps), scale, shift)
}

/// `x + out·gate`; gate `[B,1,inner]` broadcasts over `out [B,S,inner]`.
fn gated(x: &Tensor, out: &Tensor, gate: &Tensor) -> Result<Tensor> {
    x + out.broadcast_mul(gate)?
}

/// Add the learned keyframe absolute-position marker to single-pixel generated-keyframe tokens
/// (sc-18758; reference `apply_keyframes_absolute_embedding`, ported from mlx-gen-ltx's twin). Applied
/// to the patchified video hidden states immediately after `patchify_proj`. `embedding` is the
/// stream's `(1, inner)` `keyframes_abs_pos_embedding` (`None` for a model built without
/// `use_keyframes_abs_pos_embedding`, or for the audio stream, which never carries one);
/// `keyframes_mask` is `(B, T, 1)`, `> 0` marking a keyframe token (`None` = no token marked). Either
/// `None` makes this an exact no-op. The DFR token loops (sc-18789, [`crate::dfr`] / the
/// conditioned forwards) thread a real mask marking generated-keyframe slot tokens; paths with no
/// slots pass `None`.
fn apply_keyframes_embedding(
    x: &Tensor,
    embedding: Option<&Tensor>,
    keyframes_mask: Option<&Tensor>,
) -> Result<Tensor> {
    let (Some(embedding), Some(mask)) = (embedding, keyframes_mask) else {
        return Ok(x.clone());
    };
    let gate = mask.gt(0f32)?.to_dtype(x.dtype())?;
    let marker = gate.broadcast_mul(&embedding.to_dtype(x.dtype())?)?;
    x + marker
}

/// Weightless RMSNorm (unit weight) over the last axis, in f32 — the chain [`ltx_rms_adaln`] fuses;
/// kept as the tests' oracle.
#[cfg(test)]
fn rms_noweight(x: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?.contiguous()?;
    let inv = (xf.sqr()?.mean_keepdim(D::Minus1)? + eps)?
        .sqrt()?
        .recip()?;
    xf.broadcast_mul(&inv)?.to_dtype(x.dtype())
}

/// PixArt sinusoidal timestep embedding (flip_sin_to_cos, cos first), `[N,256]` f32. `ts` is `[N]`
/// f32 (already × timestep_scale_multiplier).
fn timestep_embedding(ts: &Tensor, _device: &Device) -> Result<Tensor> {
    const TIME_PROJ_DIM: usize = 256;
    candle_gen::timestep::timestep_sincos(ts, TIME_PROJ_DIM, 10_000.0, 0.0)
}

/// `table[row] + ts4[:,:,row,:]` for `row in [lo,hi)`; each result `[B,1,inner]`.
fn ada_values(table: &Tensor, ts_emb: &Tensor, lo: usize, hi: usize) -> Result<Vec<Tensor>> {
    let (num, inner) = table.dims2()?;
    let (b, s, _) = ts_emb.dims3()?;
    let ts4 = ts_emb.reshape((b, s, num, inner))?;
    let mut out = Vec::with_capacity(hi - lo);
    for row in lo..hi {
        let trow = table.narrow(0, row, 1)?.reshape((1, 1, inner))?;
        let tsrow = ts4.narrow(2, row, 1)?.squeeze(2)?; // (b,s,inner)
        out.push(trow.broadcast_add(&tsrow)?);
    }
    Ok(out)
}

struct Attention {
    training_packs: TrainingProjectionPacks,
    to_q: QLinear,
    to_k: QLinear,
    to_v: QLinear,
    to_out: QLinear,
    q_norm: Tensor,
    k_norm: Tensor,
    gate: QLinear,
    heads: usize,
    dim_head: usize,
    eps: f64,
    /// Ladder rung 3 — bounded attention (sc-18797), as a score-element budget handed to the SHARED
    /// planner (`gen_core::attention_budget` via `candle_gen::sdpa_budgeted_bhsd`).
    ///
    /// Defaults to [`candle_gen::ATTN_SCORES_BUDGET`], which is the i32-overflow guard this call
    /// site already used (sc-9116) — so an untouched load is byte-for-byte the pre-rung forward. The
    /// rung selects the tighter `CONSTRAINED_ATTN_SCORES_BUDGET`; both are the same planner at two
    /// settings, which is exactly why the budget is a value here and not a second code path.
    attn_budget: usize,
}

impl Attention {
    /// Load with explicit head dims — the cross-modal + audio attns run at the audio inner dim
    /// (heads 32 × head_dim 64 = 2048), and the q/kv input dims ride on the loaded weight shapes.
    fn load_with_dims(vb: VarBuilder, heads: usize, dim_head: usize, eps: f64) -> Result<Self> {
        Ok(Self {
            training_packs: TrainingProjectionPacks::default(),
            to_q: linear(&vb, "to_q")?,
            to_k: linear(&vb, "to_k")?,
            to_v: linear(&vb, "to_v")?,
            to_out: linear(&vb, "to_out.0")?,
            q_norm: vb.get_unchecked("q_norm.weight")?.to_dtype(vb.dtype())?,
            k_norm: vb.get_unchecked("k_norm.weight")?.to_dtype(vb.dtype())?,
            gate: linear(&vb, "to_gate_logits")?,
            heads,
            dim_head,
            eps,
            attn_budget: candle_gen::ATTN_SCORES_BUDGET,
        })
    }

    fn prepare_training(&mut self, self_attention: bool) -> Result<()> {
        if !candle_gen::train::policy::projection_enabled() {
            return Ok(());
        }
        if let (Some(q), Some(k), Some(v)) = (
            self.to_q.lora_mut(),
            self.to_k.lora_mut(),
            self.to_v.lora_mut(),
        ) {
            self.training_packs =
                TrainingProjectionPacks::prepare(q, k, v, self.gate.lora_mut(), self_attention)?;
        }
        Ok(())
    }

    /// Select ladder rung 3's score budget for this attention.
    fn set_attention_budget(&mut self, budget: usize) {
        self.attn_budget = budget;
    }

    fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        for linear in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
            &mut self.gate,
        ] {
            let path = linear.path().to_string();
            f(&path, linear)?;
        }
        Ok(())
    }

    fn visit_lora_mut(
        &mut self,
        include_gate: bool,
        f: &mut dyn FnMut(&mut LoraLinear) -> Result<()>,
    ) -> Result<()> {
        for linear in [
            &mut self.to_q,
            &mut self.to_k,
            &mut self.to_v,
            &mut self.to_out,
        ] {
            if let Some(linear) = linear.lora_mut() {
                f(linear)?;
            }
        }
        if include_gate {
            if let Some(linear) = self.gate.lora_mut() {
                f(linear)?;
            }
        }
        Ok(())
    }

    fn to_heads(&self, x: &Tensor) -> Result<Tensor> {
        candle_gen::qkv::transpose_heads(&candle_gen::qkv::split_heads(
            x,
            self.heads,
            self.dim_head,
        )?)
    }

    /// `rope` rotates the query (and the key when `k_rope` is `None`); `k_rope` rotates the key
    /// separately (cross-modal: video-positioned q, audio-positioned k, or vice-versa). `rope ==
    /// None` ⇒ no RoPE on either (text cross-attention). Self-attn when `context` is `None`.
    fn forward(
        &self,
        x: &Tensor,
        context: Option<&Tensor>,
        rope: Option<(&Tensor, &Tensor)>,
        k_rope: Option<(&Tensor, &Tensor)>,
        scales: &ScaleContext<'_>,
    ) -> Result<Tensor> {
        let ctx = context.unwrap_or(x);
        let (q, k, v, gate_logits) = if self.training_packs.active() {
            candle_gen::train::profile::cohort_reuse("ltx25:actual-compatible-dense-pack");
            self.training_packs.forward(
                x,
                context,
                self.to_q.lora().unwrap(),
                self.to_k.lora().unwrap(),
                self.to_v.lora().unwrap(),
                self.gate.lora(),
                Some(scales),
            )?
        } else {
            candle_gen::train::profile::cohort_reuse(
                "ltx25:native-incompatible-projection-fallback",
            );
            (
                self.to_q.forward_with_scales(x, scales)?,
                self.to_k.forward_with_scales(ctx, scales)?,
                self.to_v.forward_with_scales(ctx, scales)?,
                None,
            )
        };
        let composable = candle_gen::op_mode::is_composable_mode();
        let q = self.qk_norm(&q, &self.q_norm, composable)?;
        let k = self.qk_norm(&k, &self.k_norm, composable)?;
        let mut qh = self.to_heads(&q)?;
        let mut kh = self.to_heads(&k)?;
        let vh = self.to_heads(&v)?;
        if let Some((cos, sin)) = rope {
            qh = apply_split_rope(&qh, cos, sin)?;
            let (kc, ks) = k_rope.unwrap_or((cos, sin));
            kh = apply_split_rope(&kh, kc, ks)?;
        }
        // Attention in f32. i32-overflow guard (sc-9116): the video-DiT self-attn scores `[b,h,s,s]`
        // reach `i32::MAX` at max_size 1280 / long clips (49 frames → 40·40·7 = 11200 tokens →
        // `32·11200² ≈ 4.0e9 > i32::MAX`, growing with clip length), silently corrupting the tail rows
        // on the candle CUDA kernels. The shared budgeted helper chunks over the query rows
        // (byte-identical for common sizes; cross-attn to the fixed text context is a single un-chunked
        // pass). Softmax closure preserves the exact fused `softmax_last_dim` outside Composable /
        // tracked training graphs.
        let scale = 1.0 / (self.dim_head as f64).sqrt();
        let qf = qh.to_dtype(DType::F32)?.contiguous()?;
        let kf = kh.to_dtype(DType::F32)?.contiguous()?;
        let vf = vh.to_dtype(DType::F32)?.contiguous()?;
        let run_sdpa = || {
            candle_gen::fused_attention::training_sdpa_budgeted_bhsd(
                &qf,
                &kf,
                &vf,
                scale,
                None,
                |scores| {
                    if composable || scores.track_op() {
                        candle_gen::candle_nn::ops::softmax(scores, D::Minus1)
                    } else {
                        softmax_last_dim(scores)
                    }
                },
                self.attn_budget,
            )
        };
        let out = if composable || qf.track_op() || kf.track_op() || vf.track_op() {
            // Training / Composable mode: pinned to the materialized path (SW-6130; the fused
            // kernel has no backward).
            candle_gen::fused_attention::with_materialized_attention(run_sdpa)?
        } else {
            run_sdpa()?
        }; // (b,h,s,d)
        self.gated_output(&out, x, gate_logits, scales)
    }

    /// The q/k RMSNorm over the full inner width. Keeps the activation cast before weighting,
    /// matching the fused RMS forward's half-precision rounding. A tracked projection or Composable
    /// OpMode must retain its upstream graph.
    fn qk_norm(&self, x: &Tensor, weight: &Tensor, composable: bool) -> Result<Tensor> {
        if composable || x.track_op() || weight.track_op() {
            candle_gen::train::profile::cohort_reuse("ltx25:differentiable-QK-RMS");
            candle_gen::train::norm::rms_norm_cast_before_weight(x, weight, self.eps)
        } else {
            rms_norm(&x.contiguous()?, weight, self.eps as f32)
        }
    }

    /// `(b,h,s,d)` attention output → heads merged, per-head gated (`2·sigmoid(logits)`, zero-init
    /// identity, logits from the query input `x`), output-projected.
    fn gated_output(
        &self,
        out: &Tensor,
        x: &Tensor,
        gate_logits: Option<Tensor>,
        scales: &ScaleContext<'_>,
    ) -> Result<Tensor> {
        let (b, s, _) = x.dims3()?;
        let inner = self.heads * self.dim_head;
        let mut out = out
            .transpose(1, 2)?
            .reshape((b, s, inner))?
            .to_dtype(x.dtype())?;
        let logits = match gate_logits {
            Some(logits) => logits,
            None => self.gate.forward_with_scales(x, scales)?,
        };
        let gates = (sigmoid(&logits)? * 2.0)?.reshape((b, s, self.heads, 1))?;
        out = out
            .reshape((b, s, self.heads, self.dim_head))?
            .broadcast_mul(&gates)?
            .reshape((b, s, inner))?;
        self.to_out.forward_with_scales(&out, scales)
    }

    /// Text cross-attention (no RoPE) of the query rows `x` against the positive `context` and the
    /// NAG negative `nag.context`, both already prompt-modulated, through the shared NAG op. The
    /// keys and values are projected from the two contexts concatenated on the row axis; q, the
    /// gate and the output projection see only `x`. The video rows' roles come from `nag.layout`.
    fn forward_nag(
        &self,
        x: &Tensor,
        context: &Tensor,
        nag: &VideoTextNag<'_>,
        negative: &Tensor,
        scales: &ScaleContext<'_>,
    ) -> Result<Tensor> {
        use candle_gen::attention::{
            attend_nag, attention_budget_from_usize, AttnInputs, AttnPolicy,
        };
        if self.training_packs.active() {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: NAG runs on the inference projections only, not a training pack".into(),
            ));
        }
        let text = Tensor::cat(&[context, negative], 1)?;
        let composable = candle_gen::op_mode::is_composable_mode();
        let q = self.qk_norm(
            &self.to_q.forward_with_scales(x, scales)?,
            &self.q_norm,
            composable,
        )?;
        let k = self.qk_norm(
            &self.to_k.forward_with_scales(&text, scales)?,
            &self.k_norm,
            composable,
        )?;
        let v = self.to_v.forward_with_scales(&text, scales)?;
        // Attention in f32, like the unguided call.
        let qf = self.to_heads(&q)?.to_dtype(DType::F32)?.contiguous()?;
        let kf = self.to_heads(&k)?.to_dtype(DType::F32)?.contiguous()?;
        let vf = self.to_heads(&v)?.to_dtype(DType::F32)?.contiguous()?;
        let mut policy =
            AttnPolicy::dense().with_budget(attention_budget_from_usize(self.attn_budget));
        policy.scale = candle_gen::gen_core::attention::AttnScale::Explicit(
            (1.0 / (self.dim_head as f64).sqrt()) as f32,
        );
        let inputs = AttnInputs::new(&qf, &kf, &vf).with_nag(candle_gen::gen_core::nag::AttnNag {
            layout: nag.layout,
            config: nag.config,
        });
        let out = attend_nag("ltx", inputs, policy).map_err(|err| match err {
            candle_gen::CandleError::Candle(err) => err,
            other => candle_gen::candle_core::Error::Msg(other.to_string()),
        })?;
        self.gated_output(&out, x, None, scales)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.to_q
            .base_weight_bytes()
            .saturating_add(self.to_k.base_weight_bytes())
            .saturating_add(self.to_v.base_weight_bytes())
            .saturating_add(self.to_out.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.q_norm))
            .saturating_add(tensor_bytes(&self.k_norm))
            .saturating_add(self.gate.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            training_packs: TrainingProjectionPacks::default(),
            to_q: self.to_q.copy_base_to_device(device)?,
            to_k: self.to_k.copy_base_to_device(device)?,
            to_v: self.to_v.copy_base_to_device(device)?,
            to_out: self.to_out.copy_base_to_device(device)?,
            q_norm: self.q_norm.to_device(device)?,
            k_norm: self.k_norm.to_device(device)?,
            gate: self.gate.copy_base_to_device(device)?,
            heads: self.heads,
            dim_head: self.dim_head,
            eps: self.eps,
            attn_budget: self.attn_budget,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.training_packs = TrainingProjectionPacks::default();
        self.to_q.offload_frozen_base_to_host()?;
        self.to_k.offload_frozen_base_to_host()?;
        self.to_v.offload_frozen_base_to_host()?;
        self.to_out.offload_frozen_base_to_host()?;
        self.q_norm = self.q_norm.to_device(&Device::Cpu)?;
        self.k_norm = self.k_norm.to_device(&Device::Cpu)?;
        self.gate.offload_frozen_base_to_host()?;
        Ok(())
    }
}

struct FeedForward {
    proj_in: QLinear,
    proj_out: QLinear,
}

impl FeedForward {
    /// `bias` is the caller's `AvConfig::video.ff_bias` / `audio_ff_bias` (sc-18758) — `true` keeps
    /// both Linears biased (byte-identical to pre-sc-18758; this is 2.3 for both fields, and 2.5 for
    /// `audio_ff_bias` — the real 2.5 header carries no `audio_ff_bias` key, so it stays the
    /// reference absent-key default `True`). `false` (2.5's **video** `ff_bias` only) means neither
    /// `net.0.proj` nor `net.2` carries a bias; reference `FeedForward.__init__` threads a single
    /// `bias` flag to both.
    fn load(vb: VarBuilder, bias: bool) -> Result<Self> {
        Ok(Self {
            proj_in: qlinear(&vb.pp("net.0"), "proj", bias)?,
            proj_out: qlinear(&vb.pp("net"), "2", bias)?,
        })
    }
    fn forward(&self, x: &Tensor, scales: &ScaleContext<'_>) -> Result<Tensor> {
        // tanh-approx gelu.
        let hidden = self.proj_in.forward_with_scales(x, scales)?.gelu()?;
        self.proj_out.forward_with_scales(&hidden, scales)
    }

    fn base_weight_bytes(&self) -> u64 {
        self.proj_in
            .base_weight_bytes()
            .saturating_add(self.proj_out.base_weight_bytes())
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            proj_in: self.proj_in.copy_base_to_device(device)?,
            proj_out: self.proj_out.copy_base_to_device(device)?,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.proj_in.offload_frozen_base_to_host()?;
        self.proj_out.offload_frozen_base_to_host()?;
        Ok(())
    }

    fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        for linear in [&mut self.proj_in, &mut self.proj_out] {
            let path = linear.path().to_string();
            f(&path, linear)?;
        }
        Ok(())
    }

    fn visit_lora_mut(&mut self, f: &mut dyn FnMut(&mut LoraLinear) -> Result<()>) -> Result<()> {
        for linear in [&mut self.proj_in, &mut self.proj_out] {
            if let Some(linear) = linear.lora_mut() {
                f(linear)?;
            }
        }
        Ok(())
    }
}

struct AdaLayerNormSingle {
    ts_lin1: QLinear,
    ts_lin2: QLinear,
    linear: QLinear,
    dtype: DType,
}

impl AdaLayerNormSingle {
    fn load(vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            ts_lin1: linear(&vb.pp("emb.timestep_embedder"), "linear_1")?,
            ts_lin2: linear(&vb.pp("emb.timestep_embedder"), "linear_2")?,
            linear: linear(&vb, "linear")?,
            dtype: vb.dtype(),
        })
    }

    /// `ts_flat` is `[N]` f32 (already scaled). Returns `(scale_shift [N, coeff·inner], embedded
    /// [N, inner])`, bf16.
    fn forward(
        &self,
        ts_flat: &Tensor,
        device: &Device,
        scales: &ScaleContext<'_>,
    ) -> Result<(Tensor, Tensor)> {
        let proj = timestep_embedding(ts_flat, device)?.to_dtype(self.dtype)?;
        let h = self.ts_lin1.forward_with_scales(&proj, scales)?.silu()?;
        let embedded = self.ts_lin2.forward_with_scales(&h, scales)?;
        let scale_shift = self.linear.forward_with_scales(&embedded.silu()?, scales)?;
        Ok((scale_shift, embedded))
    }

    fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        for linear in [&mut self.ts_lin1, &mut self.ts_lin2, &mut self.linear] {
            let path = linear.path().to_string();
            f(&path, linear)?;
        }
        Ok(())
    }
}

/// Affine-false LayerNorm over the last axis (computed in f32, cast back) — the chain
/// [`ltx_head_adaln`] fuses; kept as the tests' oracle.
#[cfg(test)]
fn layer_norm_noaffine(x: &Tensor, eps: f64) -> Result<Tensor> {
    let xf = x.to_dtype(DType::F32)?.contiguous()?;
    let mean = xf.mean_keepdim(D::Minus1)?;
    let xc = xf.broadcast_sub(&mean)?;
    let var = xc.sqr()?.mean_keepdim(D::Minus1)?;
    let normed = xc.broadcast_div(&(var + eps)?.sqrt()?)?;
    normed.to_dtype(x.dtype())
}

// =================================================================================================
// AvDiT — the dual-modal AudioVideo DiT (sc-5495). The video stack ([`AvStream`] + gated video
// attns) + an audio stack at the audio inner dim (2048) + bidirectional cross-modal attention. Per
// block: video self+text-CA → audio self+text-CA → cross-modal (a2v updates video, v2a updates audio)
// → video FF → audio FF. Predicts `(video_velocity, audio_velocity)`. Mirrors mlx-gen-ltx `AvDiT`.
// =================================================================================================

/// Precomputed per-stream adaLN timestep tensors (`Stream::prepare`).
struct AvTs {
    ts_emb: Tensor,                // (b,1,9·inner)
    emb_ts: Tensor,                // (b,1,inner)
    prompt_ts: Tensor,             // (b,1,2·inner)
    cross_ss_ts: Option<Tensor>,   // (b,1,4·inner); None on video-only AvDiT
    cross_gate_ts: Option<Tensor>, // (b,1,inner); None on video-only AvDiT
}

/// One modality's non-block modules + dims (the video or audio half of the AV DiT).
struct AvStream {
    patchify: QLinear,
    adaln: AdaLayerNormSingle,
    prompt_adaln: AdaLayerNormSingle,
    cross_ss_adaln: Option<AdaLayerNormSingle>,
    cross_gate_adaln: Option<AdaLayerNormSingle>,
    scale_shift_table: Tensor, // (2, inner) bf16
    proj_out: QLinear,
    /// `(1, inner)` keyframe absolute-position marker (sc-18758) — the **video** stream only (the
    /// reference `_init_video` never builds this for audio), `Some` only when
    /// `cfg.use_keyframes_abs_pos_embedding`.
    keyframes_embedding: Option<Tensor>,
    inner: usize,
    coeff: usize, // adaLN row count (9 gated)
    eps: f64,
    dtype: DType,
}

impl AvStream {
    #[allow(clippy::too_many_arguments)]
    fn load(
        vb: &VarBuilder,
        patchify: &str,
        adaln: &str,
        prompt: &str,
        cross_ss: Option<&str>,
        cross_gate: Option<&str>,
        sst: &str,
        proj_out: &str,
        inner: usize,
        eps: f64,
        keyframes_embedding_key: Option<&str>,
    ) -> Result<Self> {
        // sc-18758: `require`d (not an existence probe) so a config that sets the flag but a
        // checkpoint that omits the tensor is a load error, not a silent None.
        let keyframes_embedding = keyframes_embedding_key
            .map(|k| -> Result<Tensor> { vb.get_unchecked(k)?.to_dtype(vb.dtype()) })
            .transpose()?;
        let cross_ss_adaln = cross_ss
            .map(|key| AdaLayerNormSingle::load(vb.pp(key)))
            .transpose()?;
        let cross_gate_adaln = cross_gate
            .map(|key| AdaLayerNormSingle::load(vb.pp(key)))
            .transpose()?;
        Ok(Self {
            patchify: linear(vb, patchify)?,
            adaln: AdaLayerNormSingle::load(vb.pp(adaln))?,
            prompt_adaln: AdaLayerNormSingle::load(vb.pp(prompt))?,
            cross_ss_adaln,
            cross_gate_adaln,
            scale_shift_table: vb.get_unchecked(sst)?.to_dtype(vb.dtype())?,
            proj_out: linear(vb, proj_out)?,
            keyframes_embedding,
            inner,
            coeff: 9,
            eps,
            dtype: vb.dtype(),
        })
    }

    fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        for linear in [&mut self.patchify, &mut self.proj_out] {
            let path = linear.path().to_string();
            f(&path, linear)?;
        }
        self.adaln.visit_adaptable_mut(f)?;
        self.prompt_adaln.visit_adaptable_mut(f)?;
        if let Some(cross_ss_adaln) = &mut self.cross_ss_adaln {
            cross_ss_adaln.visit_adaptable_mut(f)?;
        }
        if let Some(cross_gate_adaln) = &mut self.cross_gate_adaln {
            cross_gate_adaln.visit_adaptable_mut(f)?;
        }
        Ok(())
    }

    /// adaLN-single + prompt/cross controllers for a uniform T2V timestep `sigma`.
    fn ts_embeds(
        &self,
        sigma: f64,
        ts_mult: f64,
        b: usize,
        device: &Device,
        scales: &ScaleContext<'_>,
    ) -> Result<AvTs> {
        let ts_scaled = (sigma * ts_mult) as f32;
        let ts_flat = Tensor::from_vec(vec![ts_scaled; b], (b,), device)?;
        self.ts_embeds_flat(&ts_flat, &ts_flat, b, 1, device, scales)
    }

    /// adaLN-single controllers for a per-token video timestep table `[B, S]`.
    ///
    /// LTX image/keyframe and IC-LoRA conditioning feeds `sigma * denoise_mask` per token. Keeping
    /// that table here (instead of collapsing it to a scalar) is load-bearing: fully pinned tokens
    /// receive timestep zero while generation tokens receive the current schedule sigma.
    fn ts_embeds_tokens(
        &self,
        timesteps: &Tensor,
        ts_mult: f64,
        device: &Device,
        scales: &ScaleContext<'_>,
    ) -> Result<AvTs> {
        let (b, s) = timesteps.dims2()?;
        let ts_flat = (timesteps.to_dtype(DType::F32)? * ts_mult)?
            .flatten_all()?
            .contiguous()?;
        // Prompt adaLN uses one shared modulation per sample (`timestep[:, :1]`), not one per latent
        // token; otherwise its sequence length would not broadcast over the text context.
        let prompt_flat = (timesteps.narrow(1, 0, 1)?.to_dtype(DType::F32)? * ts_mult)?
            .flatten_all()?
            .contiguous()?;
        self.ts_embeds_flat(&ts_flat, &prompt_flat, b, s, device, scales)
    }

    fn ts_embeds_flat(
        &self,
        ts_flat: &Tensor,
        prompt_flat: &Tensor,
        b: usize,
        s: usize,
        device: &Device,
        scales: &ScaleContext<'_>,
    ) -> Result<AvTs> {
        let inner = self.inner;
        let (ss, emb) = self.adaln.forward(ts_flat, device, scales)?;
        let (pss, _) = self.prompt_adaln.forward(prompt_flat, device, scales)?;
        let cross_ss_ts = self
            .cross_ss_adaln
            .as_ref()
            .map(|adaln| {
                let (css, _) = adaln.forward(ts_flat, device, scales)?;
                css.reshape((b, s, 4 * inner))
            })
            .transpose()?;
        let cross_gate_ts = self
            .cross_gate_adaln
            .as_ref()
            .map(|adaln| {
                let (cgs, _) = adaln.forward(ts_flat, device, scales)?;
                cgs.reshape((b, s, inner))
            })
            .transpose()?;
        Ok(AvTs {
            ts_emb: ss.reshape((b, s, self.coeff * inner))?,
            emb_ts: emb.reshape((b, s, inner))?,
            prompt_ts: pss.reshape((b, 1, 2 * inner))?,
            cross_ss_ts,
            cross_gate_ts,
        })
    }

    fn output_head(
        &self,
        h: &Tensor,
        emb_ts: &Tensor,
        scales: &ScaleContext<'_>,
    ) -> Result<Tensor> {
        let (scale, shift) = output_scale_shift(&self.scale_shift_table, emb_ts, self.inner)?;
        self.proj_out
            .forward_with_scales(&ltx_head_adaln(h, self.eps, &scale, &shift)?, scales)
    }
}

/// Broadcast the output adaLN table across the full token-wise timestep embedding `[B,S,D]`.
/// Uniform T2V has `S=1`; conditioned I2V/keyframe/clip paths carry one embedding per video token.
fn output_scale_shift(table: &Tensor, emb_ts: &Tensor, inner: usize) -> Result<(Tensor, Tensor)> {
    let (b, s, d) = emb_ts.dims3()?;
    if d != inner {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "LTX output timestep width {d} does not match stream width {inner}"
        )));
    }
    let table = table.reshape((1, 1, 2, inner))?;
    let ss = table.broadcast_add(&emb_ts.reshape((b, s, 1, inner))?)?;
    let shift = ss.narrow(2, 0, 1)?.squeeze(2)?;
    let scale = ss.narrow(2, 1, 1)?.squeeze(2)?;
    Ok((scale, shift))
}

/// Borrowed per-stream args threaded into an [`AvBlock`].
struct AvStreamArgs<'a> {
    scales: &'a ScaleContext<'a>,
    ts_emb: &'a Tensor,
    prompt_ts: &'a Tensor,
    context: &'a Tensor,
    cos: &'a Tensor,
    sin: &'a Tensor,
    cross_cos: &'a Tensor,
    cross_sin: &'a Tensor,
    cross_ss_ts: Option<&'a Tensor>,
    cross_gate_ts: Option<&'a Tensor>,
    /// NAG of this stream's text cross-attention. Only the video stream ever carries one: audio
    /// tokens are never guided.
    nag: Option<VideoTextNag<'a>>,
}

/// The NAG negative prompt of one LTX render (SW-F405 / SW-7522): its video text context, encoded
/// by the same Gemma + connector pass as the positive prompt, and the resolved controls. It guides
/// the video text cross-attention of the generated video rows only (see
/// [`gen_core_ltx::nag`]). Counts the denoise transitions it guided, for the execution receipt.
pub struct LtxNagText {
    video_context: Tensor,
    config: candle_gen::gen_core::NagConfig,
    guided_steps: std::sync::atomic::AtomicU32,
}

impl LtxNagText {
    /// `video_context` is the negative prompt's `[1, L, 4096]` video connector output.
    pub fn new(video_context: Tensor, config: candle_gen::gen_core::NagConfig) -> Self {
        Self {
            video_context,
            config,
            guided_steps: std::sync::atomic::AtomicU32::new(0),
        }
    }

    /// The resolved guidance controls.
    pub fn config(&self) -> &candle_gen::gen_core::NagConfig {
        &self.config
    }

    /// Record `steps` completed denoise transitions that ran guided (none under the bypass).
    pub(crate) fn record_steps(&self, steps: usize) {
        if !self.config.is_active() {
            return;
        }
        self.guided_steps.fetch_add(
            u32::try_from(steps).unwrap_or(u32::MAX),
            std::sync::atomic::Ordering::Relaxed,
        );
    }

    /// Denoise transitions that ran guided so far.
    pub fn guided_steps(&self) -> u32 {
        self.guided_steps.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// One evaluation's NAG binding: the render's negative text and the role of every video query row
/// ([`gen_core_ltx::nag::video_nag_rows`]).
#[derive(Clone, Copy)]
pub(crate) struct LtxVideoNag<'a> {
    pub(crate) text: &'a LtxNagText,
    pub(crate) rows: &'a [candle_gen::gen_core::nag::NagSpan],
}

/// The NAG roles of a conditioned video token state's rows: its generated grid rows and
/// generated-keyframe slots are targets, its in-place and appended conditioning rows are shared
/// ([`gen_core_ltx::nag::video_nag_rows`]).
pub(crate) fn video_nag_rows_for_state(
    state: &crate::conditioning::VideoTokenState,
) -> Result<Vec<candle_gen::gen_core::nag::NagSpan>> {
    let batch = state.denoise_mask.dim(0)?;
    let values = state
        .denoise_mask
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()?;
    let slots = state.generated_keyframe_layout.as_ref().map(|layout| {
        layout.first_token
            ..layout.first_token + layout.tokens_per_keyframe * layout.pixel_frame_indices.len()
    });
    gen_core_ltx::nag::video_nag_rows_batched(&values, batch, state.target_tokens, slots)
        .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))
}

/// The per-forward form of an [`LtxVideoNag`] the blocks read: the negative context at the stream
/// dtype and batch, the packed-row layout and the controls.
#[derive(Clone, Copy)]
struct VideoTextNag<'a> {
    context: &'a Tensor,
    layout: &'a candle_gen::gen_core::nag::NagLayout,
    config: &'a candle_gen::gen_core::NagConfig,
}

/// Bind `nag` to a forward over `video_rows` query rows attending `positive` (`[B, Lp, D]`): the
/// negative context cast and broadcast to the positive's dtype and batch, and the layout.
fn prepare_video_nag(
    nag: Option<LtxVideoNag<'_>>,
    positive: &Tensor,
    video_rows: usize,
) -> Result<Option<(Tensor, candle_gen::gen_core::nag::NagLayout)>> {
    // phi 0 or alpha 0 is the exact bypass: the unguided call, no negative work.
    let Some(nag) = nag.filter(|nag| nag.text.config.is_active()) else {
        return Ok(None);
    };
    let (b, positive_rows, width) = positive.dims3()?;
    let negative = nag.text.video_context.to_dtype(positive.dtype())?;
    let (nb, negative_rows, nwidth) = negative.dims3()?;
    if nwidth != width || (nb != b && nb != 1) {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "ltx NAG: negative video context {:?} does not match the positive {:?}",
            negative.dims(),
            positive.dims()
        )));
    }
    let negative = if nb == b {
        negative
    } else {
        negative
            .broadcast_as((b, negative_rows, width))?
            .contiguous()?
    };
    let layout = gen_core_ltx::nag::video_text_nag_layout(nag.rows, positive_rows, negative_rows)
        .map_err(|err| candle_gen::candle_core::Error::Msg(err.to_string()))?;
    if layout.query_rows() != video_rows {
        return Err(candle_gen::candle_core::Error::Msg(format!(
            "ltx NAG: {} declared video rows for a {video_rows}-row video stream",
            layout.query_rows()
        )));
    }
    Ok(Some((negative, layout)))
}

#[cfg(test)]
#[allow(clippy::items_after_test_module)]
pub(crate) mod tests {
    use super::*;
    use candle_gen::candle_core::Shape;
    use candle_gen::candle_nn::VarBuilder;
    use candle_gen::gen_core::train::TrainingConfig;
    use candle_gen::op_mode::{with_op_mode, OpMode};
    use candle_gen::train::checkpoint::{load_resume, save_resume};
    use candle_gen::train::flow_match::save_adapter;
    use candle_gen::train::gradient_checkpoint::checkpointed_backward;
    use candle_gen::train::lora::{build_lora_targets, save_lora_peft};
    use candle_gen::train::merge::read_adapter;
    use candle_gen::train::optim::TrainOptimizer;
    use std::collections::HashMap;

    #[test]
    fn conditioned_output_head_preserves_every_token_timestep() -> Result<()> {
        let device = Device::Cpu;
        let table = Tensor::zeros((2, 4), DType::F32, &device)?;
        let emb = Tensor::arange(0f32, 24f32, &device)?.reshape((2, 3, 4))?;
        let (scale, shift) = output_scale_shift(&table, &emb, 4)?;
        assert_eq!(scale.dims(), &[2, 3, 4]);
        assert_eq!(shift.dims(), &[2, 3, 4]);
        assert_eq!(
            scale.flatten_all()?.to_vec1::<f32>()?,
            emb.flatten_all()?.to_vec1::<f32>()?
        );
        assert_eq!(
            shift.flatten_all()?.to_vec1::<f32>()?,
            emb.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn apply_keyframes_embedding_is_a_no_op_without_embedding_or_mask() -> Result<()> {
        let device = Device::Cpu;
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 2, 2), &device)?;
        let embedding = Tensor::from_vec(vec![10.0f32, 20.0], (1, 2), &device)?;
        let mask = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2, 1), &device)?;

        // No embedding configured (a pre-sc-18758 / 2.3 model, or the audio stream) → passthrough.
        let got = apply_keyframes_embedding(&x, None, Some(&mask))?;
        assert_eq!(
            got.flatten_all()?.to_vec1::<f32>()?,
            x.flatten_all()?.to_vec1::<f32>()?
        );

        // Embedding configured but no mask supplied (a path with no generated slots) → passthrough.
        let got2 = apply_keyframes_embedding(&x, Some(&embedding), None)?;
        assert_eq!(
            got2.flatten_all()?.to_vec1::<f32>()?,
            x.flatten_all()?.to_vec1::<f32>()?
        );
        Ok(())
    }

    #[test]
    fn apply_keyframes_embedding_marks_only_gated_tokens() -> Result<()> {
        let device = Device::Cpu;
        // (1, 2, 2): token 0 marked (mask > 0), token 1 not.
        let x = Tensor::from_vec(vec![1.0f32, 2.0, 3.0, 4.0], (1, 2, 2), &device)?;
        let embedding = Tensor::from_vec(vec![10.0f32, 20.0], (1, 2), &device)?;
        let mask = Tensor::from_vec(vec![1.0f32, 0.0], (1, 2, 1), &device)?;

        let got = apply_keyframes_embedding(&x, Some(&embedding), Some(&mask))?;
        let out = got.flatten_all()?.to_vec1::<f32>()?;
        assert!((out[0] - 11.0).abs() < 1e-6);
        assert!((out[1] - 22.0).abs() < 1e-6);
        assert!((out[2] - 3.0).abs() < 1e-6);
        assert!((out[3] - 4.0).abs() < 1e-6);
        Ok(())
    }

    #[test]
    fn prepared_av_request_reuses_once_and_rejects_stale_identity() -> Result<()> {
        let device = Device::Cpu;
        let video = Tensor::zeros((1, 2, 128), DType::F32, &device)?;
        let audio = Tensor::zeros((1, 3, 128), DType::F32, &device)?;
        let video_grid = Tensor::zeros((1, 3, 2, 2), DType::F32, &device)?;
        let audio_grid = Tensor::zeros((1, 1, 3, 2), DType::F32, &device)?;
        let prepared = PreparedAvRequest::new(17, &video, &audio, &video_grid, &audio_grid)?;

        // One preparation remains valid for every same-spec denoise latent in the request.
        for _ in 0..2 {
            let next_video = Tensor::ones((1, 2, 128), DType::F32, &device)?;
            let next_audio = Tensor::ones((1, 3, 128), DType::F32, &device)?;
            prepared.validate(17, &next_video, &next_audio, &video_grid, &audio_grid)?;
        }

        // A same-shape replacement grid can carry different positions and must be rebuilt.
        let changed_grid = Tensor::ones((1, 3, 2, 2), DType::F32, &device)?;
        assert!(prepared
            .validate(17, &video, &audio, &changed_grid, &audio_grid)
            .is_err());
        let rebuilt = PreparedAvRequest::new(17, &video, &audio, &changed_grid, &audio_grid)?;
        rebuilt.validate(17, &video, &audio, &changed_grid, &audio_grid)?;

        let wrong_geometry = Tensor::zeros((1, 4, 128), DType::F32, &device)?;
        assert!(prepared
            .validate(17, &video, &wrong_geometry, &video_grid, &audio_grid)
            .is_err());
        let wrong_dtype = video.to_dtype(DType::F16)?;
        assert!(prepared
            .validate(17, &wrong_dtype, &audio, &video_grid, &audio_grid)
            .is_err());
        let mut wrong_device = prepared.clone();
        wrong_device.video_latent.device = DeviceLocation::Metal { gpu_id: 7 };
        assert!(wrong_device
            .validate(17, &video, &audio, &video_grid, &audio_grid)
            .is_err());
        assert!(prepared
            .validate(18, &video, &audio, &video_grid, &audio_grid)
            .is_err());
        Ok(())
    }

    #[test]
    fn dev_attention_controls_skip_only_the_declared_attention_calls() {
        let stg = AvPerturbation::stg([28]);
        assert_eq!(
            stg.attention_plan(27),
            AvAttentionPlan {
                run_self: true,
                run_cross_modal: true
            }
        );
        assert_eq!(
            stg.attention_plan(28),
            AvAttentionPlan {
                run_self: false,
                run_cross_modal: true
            }
        );
        assert_eq!(
            AvPerturbation::modality_isolated().attention_plan(28),
            AvAttentionPlan {
                run_self: true,
                run_cross_modal: false
            }
        );

        // Verify to_block_stack_policy() produces the exact same (run_self, run_cross_modal)
        // control tuple as attention_plan(index) across all 4 perturbation combinations.
        let mut both = AvPerturbation::stg([28]);
        both.isolate_modalities = true;
        for pert in [
            AvPerturbation::none(),
            AvPerturbation::stg([28]),
            AvPerturbation::modality_isolated(),
            both,
        ] {
            let (branch, policy) = pert.to_block_stack_policy();
            for idx in [0usize, 27, 28, 29] {
                let action = policy.action_for(idx, branch);
                assert_eq!(
                    AvAttentionPlan {
                        run_self: action.run_self_attention(),
                        run_cross_modal: action.run_cross_modal_attention(),
                    },
                    pert.attention_plan(idx),
                    "BlockStack policy must match AvPerturbation::attention_plan at block {idx}"
                );
            }
        }

        // Structural mutation witness: both joint and single-video Dev block loops must route
        // perturbation through BlockStack (`to_block_stack_policy` + `ctx.perturbation`) in both
        // residency modes so hooks.perturb / BlockStackConfig overrides take effect, never skipping
        // a whole block by name.
        let source = include_str!("transformer.rs");
        let prod_start = source
            .rfind("impl AvDiT {")
            .expect("transformer.rs must contain impl AvDiT");
        let prod_source = &source[prod_start..];
        assert_eq!(
            prod_source
                .matches("perturbation.to_block_stack_policy()")
                .count(),
            2,
            "joint and video-only entry points must both route through to_block_stack_policy"
        );
        assert_eq!(
            prod_source
                .matches("ctx.perturbation.run_self_attention()")
                .count(),
            4,
            "all four resident/streamed production loops must consume ctx.perturbation self-attention"
        );
        assert_eq!(
            prod_source
                .matches("ctx.perturbation.run_cross_modal_attention()")
                .count(),
            2,
            "both AV production loops must consume ctx.perturbation cross-modal attention"
        );
        assert!(source.contains("if control.run_cross_modal"));
        assert!(source.contains("let x = if run_self"));
    }

    #[test]
    fn block_stack_ltx_hooks_override_perturbation_and_execute_full_lifecycle() {
        use candle_gen::block_stack::{
            BlockCheckpointPolicy, BlockHookContext, BlockObservationPolicy, BlockObservationTap,
            BlockPerturbationAction, BlockStackConfig, BlockStackHooks, CandleBlockStack,
            ExtraKvPayload,
        };
        use candle_gen::gen_core::CancelFlag;

        struct LtxContractHooks {
            events: Vec<String>,
            recompute_count: usize,
        }

        impl BlockStackHooks<usize> for LtxContractHooks {
            type ExtraKv = usize;

            fn handles_checkpoint(&self) -> bool {
                true
            }

            fn on_window_open(
                &mut self,
                _group_index: usize,
                range: std::ops::Range<usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events
                    .push(format!("open:{}..{}", range.start, range.end));
                Ok(())
            }

            fn on_window_evict(&mut self, _group_index: usize, range: std::ops::Range<usize>) {
                self.events
                    .push(format!("evict:{}..{}", range.start, range.end));
            }

            fn perturb(
                &mut self,
                ctx: &BlockHookContext<'_>,
                policy_action: BlockPerturbationAction,
            ) -> BlockPerturbationAction {
                // Override block 1 to SkipSelfAndIsolateModality even though policy had None.
                if ctx.local_index == 1 {
                    BlockPerturbationAction::SkipSelfAndIsolateModality
                } else {
                    policy_action
                }
            }

            fn extra_kv(
                &mut self,
                _state: &usize,
                ctx: &BlockHookContext<'_>,
            ) -> candle_gen::gen_core::Result<Option<ExtraKvPayload<usize>>> {
                Ok((ctx.local_index == 2).then(|| ExtraKvPayload::new(ctx.global_index, 7)))
            }

            fn checkpoint<F>(
                &mut self,
                state: usize,
                _ctx: &BlockHookContext<'_>,
                mut run_block: F,
            ) -> candle_gen::gen_core::Result<usize>
            where
                F: FnMut(usize) -> candle_gen::gen_core::Result<usize>,
            {
                let _ = run_block(state)?;
                self.recompute_count += 1;
                run_block(state)
            }

            fn observe(
                &mut self,
                tap: BlockObservationTap<'_, usize>,
            ) -> candle_gen::gen_core::Result<()> {
                self.events
                    .push(format!("observe:{}:{}", tap.ctx.local_index, tap.state));
                Ok(())
            }
        }

        let stack = CandleBlockStack::new(AvDiT::block_stack_layout_for(4, 2, true)).unwrap();
        let (branch, policy) = AvPerturbation::stg([0]).to_block_stack_policy();
        let stack_cfg = BlockStackConfig::windowed(2)
            .with_branch(branch)
            .with_perturbation(policy)
            .with_checkpoint(BlockCheckpointPolicy::Layers(vec![2]))
            .with_observation(BlockObservationPolicy::Layers(vec![1, 3]));
        let mut hooks = LtxContractHooks {
            events: Vec::new(),
            recompute_count: 0,
        };
        let mut observed_plans = Vec::new();
        let (out, diag) = candle_gen::block_stack::run_streamed(
            &stack,
            &Device::Cpu,
            0,
            &stack_cfg,
            &CancelFlag::default(),
            0usize,
            &mut hooks,
            || Ok(()),
            |_view, idx| Ok(idx),
            |_blk, state, kv, ctx| {
                let action = ctx.perturbation;
                observed_plans.push((
                    ctx.local_index,
                    AvAttentionPlan {
                        run_self: action.run_self_attention(),
                        run_cross_modal: action.run_cross_modal_attention(),
                    },
                ));
                Ok(state + 1 + kv.map_or(0, |p| p.payload))
            },
        )
        .unwrap();

        assert_eq!(out, 11); // 4 blocks (+1 each) + 7 extra_kv on block 2
        assert_eq!(hooks.recompute_count, 1);
        assert_eq!(diag.windows_opened, 2);
        assert_eq!(diag.evictions, 2);
        assert_eq!(diag.checkpoints_applied, 1);
        assert_eq!(diag.perturbations_applied, 2); // policy block 0 + hook override block 1
        assert_eq!(diag.extra_kv_injections, 1);
        assert_eq!(diag.observations_emitted, 2);
        assert_eq!(
            observed_plans[0],
            (
                0,
                AvAttentionPlan {
                    run_self: false,
                    run_cross_modal: true
                }
            )
        );
        assert_eq!(
            observed_plans[1],
            (
                1,
                AvAttentionPlan {
                    run_self: false,
                    run_cross_modal: false
                }
            )
        );
        assert!(hooks.events.contains(&"open:0..2".to_string()));
        assert!(hooks.events.contains(&"evict:2..4".to_string()));
        assert!(hooks.events.iter().any(|e| e.starts_with("observe:1:")));
        assert!(hooks.events.iter().any(|e| e.starts_with("observe:3:")));
    }

    pub(crate) fn tiny_cfg() -> AvConfig {
        AvConfig {
            video: TransformerConfig {
                num_layers: 1,
                num_heads: 1,
                head_dim: 12,
                norm_eps: 1e-6,
                rope_theta: 10000.0,
                rope_max_pos: [20, 64, 64],
                timestep_scale_multiplier: 1000.0,
                ff_bias: true,
                use_keyframes_abs_pos_embedding: false,
            },
            audio_heads: 1,
            audio_head_dim: 12,
            audio_max_pos: 20,
            cross_inner: 12,
            cross_max_pos: 20,
            caption_feature_version: AvConfig::ltx_2_3().caption_feature_version,
            audio_ff_bias: true,
        }
    }

    /// A deliberately tiny shape with the two LTX-2.5 DiT deltas enabled. Keeping the lifecycle
    /// test on this config catches a trainer accidentally falling back to the 2.3 FF-bias layout.
    fn tiny_cfg_25() -> AvConfig {
        let mut cfg = tiny_cfg();
        cfg.video.ff_bias = false;
        cfg.video.use_keyframes_abs_pos_embedding = true;
        cfg
    }

    fn put<S: Into<Shape>>(
        map: &mut HashMap<String, Tensor>,
        key: impl Into<String>,
        shape: S,
        dev: &Device,
    ) {
        map.insert(
            key.into(),
            Tensor::randn(0f32, 0.08f32, shape, dev).unwrap(),
        );
    }

    fn put_linear(
        map: &mut HashMap<String, Tensor>,
        key: &str,
        out: usize,
        input: usize,
        dev: &Device,
    ) {
        put(map, format!("{key}.weight"), (out, input), dev);
        put(map, format!("{key}.bias"), out, dev);
    }

    fn put_adaln(
        map: &mut HashMap<String, Tensor>,
        key: &str,
        inner: usize,
        coeff: usize,
        dev: &Device,
    ) {
        put_linear(
            map,
            &format!("{key}.emb.timestep_embedder.linear_1"),
            inner,
            256,
            dev,
        );
        put_linear(
            map,
            &format!("{key}.emb.timestep_embedder.linear_2"),
            inner,
            inner,
            dev,
        );
        put_linear(map, &format!("{key}.linear"), coeff * inner, inner, dev);
    }

    fn put_attention(
        map: &mut HashMap<String, Tensor>,
        key: &str,
        inner: usize,
        heads: usize,
        dev: &Device,
    ) {
        for leaf in ["to_q", "to_k", "to_v", "to_out.0"] {
            put_linear(map, &format!("{key}.{leaf}"), inner, inner, dev);
        }
        put_linear(map, &format!("{key}.to_gate_logits"), heads, inner, dev);
        put(map, format!("{key}.q_norm.weight"), inner, dev);
        put(map, format!("{key}.k_norm.weight"), inner, dev);
    }

    fn put_ff(map: &mut HashMap<String, Tensor>, key: &str, inner: usize, dev: &Device) {
        put_linear(map, &format!("{key}.net.0.proj"), 2 * inner, inner, dev);
        put_linear(map, &format!("{key}.net.2"), inner, 2 * inner, dev);
    }

    pub(crate) fn weights(cfg: &AvConfig, dev: &Device) -> HashMap<String, Tensor> {
        let mut map = HashMap::new();
        let vi = cfg.video.inner_dim();
        let ai = cfg.audio_inner();
        put_linear(&mut map, "patchify_proj", vi, 8, dev);
        put_linear(&mut map, "proj_out", 8, vi, dev);
        put(&mut map, "scale_shift_table", (2, vi), dev);
        if cfg.video.use_keyframes_abs_pos_embedding {
            put(&mut map, "keyframes_abs_pos_embedding", (1, vi), dev);
        }
        put_adaln(&mut map, "adaln_single", vi, 9, dev);
        put_adaln(&mut map, "prompt_adaln_single", vi, 2, dev);
        put_adaln(&mut map, "av_ca_video_scale_shift_adaln_single", vi, 4, dev);
        put_adaln(&mut map, "av_ca_a2v_gate_adaln_single", vi, 1, dev);

        put_linear(&mut map, "audio_patchify_proj", ai, 8, dev);
        put_linear(&mut map, "audio_proj_out", 8, ai, dev);
        put(&mut map, "audio_scale_shift_table", (2, ai), dev);
        put_adaln(&mut map, "audio_adaln_single", ai, 9, dev);
        put_adaln(&mut map, "audio_prompt_adaln_single", ai, 2, dev);
        put_adaln(&mut map, "av_ca_audio_scale_shift_adaln_single", ai, 4, dev);
        put_adaln(&mut map, "av_ca_v2a_gate_adaln_single", ai, 1, dev);

        for i in 0..cfg.video.num_layers {
            let p = format!("transformer_blocks.{i}");
            put_attention(
                &mut map,
                &format!("{p}.attn1"),
                vi,
                cfg.video.num_heads,
                dev,
            );
            put_attention(
                &mut map,
                &format!("{p}.attn2"),
                vi,
                cfg.video.num_heads,
                dev,
            );
            put_ff(&mut map, &format!("{p}.ff"), vi, dev);
            put(&mut map, format!("{p}.scale_shift_table"), (9, vi), dev);
            put(
                &mut map,
                format!("{p}.prompt_scale_shift_table"),
                (2, vi),
                dev,
            );

            put_attention(
                &mut map,
                &format!("{p}.audio_attn1"),
                ai,
                cfg.audio_heads,
                dev,
            );
            put_attention(
                &mut map,
                &format!("{p}.audio_attn2"),
                ai,
                cfg.audio_heads,
                dev,
            );
            put_ff(&mut map, &format!("{p}.audio_ff"), ai, dev);
            put(
                &mut map,
                format!("{p}.audio_scale_shift_table"),
                (9, ai),
                dev,
            );
            put(
                &mut map,
                format!("{p}.audio_prompt_scale_shift_table"),
                (2, ai),
                dev,
            );
            put_attention(
                &mut map,
                &format!("{p}.audio_to_video_attn"),
                cfg.cross_inner,
                cfg.audio_heads,
                dev,
            );
            put_attention(
                &mut map,
                &format!("{p}.video_to_audio_attn"),
                cfg.cross_inner,
                cfg.audio_heads,
                dev,
            );
            put(
                &mut map,
                format!("{p}.scale_shift_table_a2v_ca_audio"),
                (5, ai),
                dev,
            );
            put(
                &mut map,
                format!("{p}.scale_shift_table_a2v_ca_video"),
                (5, vi),
                dev,
            );
        }
        map
    }

    fn inputs(dev: &Device) -> (Tensor, Tensor, Tensor) {
        let latent = Tensor::randn(0f32, 1f32, (1, 2, 8), dev).unwrap();
        let context = Tensor::randn(0f32, 1f32, (1, 3, 12), dev).unwrap();
        let positions = Tensor::from_vec(
            vec![
                0f32, 1., 1., 2., // time
                0., 1., 0., 1., // height
                0., 1., 1., 2., // width
            ],
            (1, 3, 2, 2),
            dev,
        )
        .unwrap();
        (latent, context, positions)
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn zero_adapter_matches_inference_avdit_video_path() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let map = weights(&cfg, &dev);
        let mut train = AvDiT::new_video_only(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        // Install the real adapter surface at its defined zero-delta initialization (A random,
        // B zero). This is stronger than comparing an adapter-free model: every LoraLinear branch
        // executes while the residual remains mathematically zero.
        let suffixes = LTX_ATTN_TARGETS.map(str::to_string);
        let installed = build_lora_targets(&mut train, &suffixes, 2, 2.0, 7, &dev).unwrap();
        assert_eq!(installed.len(), 8 * cfg.video.num_layers);
        let inference = AvDiT::new(VarBuilder::from_tensors(map, DType::F32, &dev), &cfg).unwrap();
        let (latent, context, positions) = inputs(&dev);
        let a = with_op_mode(OpMode::Composable, || {
            train
                .forward_video_only(&latent, 0.37, &context, &positions)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
        });
        let b = inference
            .forward_video_only(&latent, 0.37, &context, &positions)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let diff = (a - b)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            diff < 2e-3,
            "train/inference video velocity max diff {diff}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::zero_adapter_matches_inference_avdit_video_path"
        );
    }

    fn assert_trained_lora_inference_roundtrip(dev: Device, tag: &str) {
        let cfg = tiny_cfg_25();
        let map = weights(&cfg, &dev);
        let mut train = AvDiT::new_video_only(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        let suffixes = LTX_ATTN_TARGETS.map(str::to_string);
        let set = build_lora_targets(&mut train, &suffixes, 2, 2.0, 17, &dev).unwrap();
        let (latent, context, positions) = inputs(&dev);
        // One real optimizer update through the unified video-only AvDiT. LoRA starts with B=0, so
        // this first step updates B from a genuine velocity loss and makes the saved adapter nonzero.
        let grads = with_op_mode(OpMode::Composable, || {
            let loss = train
                .forward_video_only(&latent, 0.37, &context, &positions)
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap();
            loss.backward().unwrap()
        });
        let mut opt = TrainOptimizer::from_config("adamw", set.vars.clone(), 1e-2, 0.0).unwrap();
        opt.step(&grads).unwrap();

        let path_tmp = tempfile::tempdir().unwrap();
        let path = path_tmp
            .path()
            .join(format!("ltx_infer_lora_roundtrip_{tag}.safetensors"));
        let ltx25_metadata = HashMap::from([
            ("lora_rank".to_string(), "2".to_string()),
            ("lora_alpha".to_string(), "2".to_string()),
        ]);
        save_lora_peft(&set, "", &ltx25_metadata, &path).unwrap();

        // The declared header is authoritative on LTX-2.5: a rank mismatch or a missing rank is
        // rejected before a residual can be installed, rather than falling back to the factor shape.
        let wrong_rank_path = path_tmp
            .path()
            .join(format!("ltx_bad_rank_{tag}.safetensors"));
        save_lora_peft(
            &set,
            "",
            &HashMap::from([
                ("lora_rank".to_string(), "3".to_string()),
                ("lora_alpha".to_string(), "2".to_string()),
            ]),
            &wrong_rank_path,
        )
        .unwrap();
        let mut wrong_rank = AvDiT::new(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let wrong_rank_error = crate::adapters::install_ltx25_adapters(
            &mut wrong_rank,
            &[candle_gen::gen_core::AdapterSpec::new(
                wrong_rank_path.clone(),
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            )],
        )
        .unwrap_err()
        .to_string();
        assert!(
            wrong_rank_error.contains("declares lora_rank 3"),
            "{wrong_rank_error}"
        );

        let missing_rank_path = path_tmp
            .path()
            .join(format!("ltx_missing_rank_{tag}.safetensors"));
        save_lora_peft(
            &set,
            "",
            &HashMap::from([("lora_alpha".to_string(), "2".to_string())]),
            &missing_rank_path,
        )
        .unwrap();
        let mut missing_rank = AvDiT::new(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let missing_rank_error = crate::adapters::install_ltx25_adapters(
            &mut missing_rank,
            &[candle_gen::gen_core::AdapterSpec::new(
                missing_rank_path.clone(),
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            )],
        )
        .unwrap_err()
        .to_string();
        assert!(
            missing_rank_error.contains("missing required `lora_rank`"),
            "{missing_rank_error}"
        );
        let spec = candle_gen::gen_core::AdapterSpec::new(
            path.clone(),
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        );

        let mut inference = AvDiT::new(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let base = inference
            .forward_video_only(&latent, 0.37, &context, &positions)
            .unwrap();
        let report =
            crate::adapters::install_ltx25_adapters(&mut inference, std::slice::from_ref(&spec))
                .unwrap();
        assert_eq!(report.applied, 8);
        assert_eq!(report.skipped_keys, 0);
        let adapted = inference
            .forward_video_only(&latent, 0.37, &context, &positions)
            .unwrap();
        let effect = (adapted.clone() - &base)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(effect > 1e-6, "nonzero trained factors must change output");

        // Saving and loading a second copy must reproduce the adapted prediction exactly. This is
        // intentionally a separate DiT, so bypassing the adapter install cannot borrow the first
        // model's in-memory residuals.
        let mut reloaded = AvDiT::new(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        crate::adapters::install_ltx25_adapters(&mut reloaded, std::slice::from_ref(&spec))
            .unwrap();
        let reproduced = reloaded
            .forward_video_only(&latent, 0.37, &context, &positions)
            .unwrap();
        let roundtrip_diff = (adapted - reproduced)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            roundtrip_diff < 1e-6,
            "saved LTX-2.5 LoRA must reproduce on reload"
        );

        let mut scale_zero =
            AvDiT::new(VarBuilder::from_tensors(map, DType::F32, &dev), &cfg).unwrap();
        let zero_spec = candle_gen::gen_core::AdapterSpec::new(
            path.clone(),
            0.0,
            candle_gen::gen_core::AdapterKind::Lora,
        );
        crate::adapters::install_ltx25_adapters(&mut scale_zero, &[zero_spec]).unwrap();
        let zero = scale_zero
            .forward_video_only(&latent, 0.37, &context, &positions)
            .unwrap();
        let zero_diff = (zero - base)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(zero_diff, 0.0, "scale=0 must be an exact base no-op");
        std::fs::remove_file(wrong_rank_path).ok();
        std::fs::remove_file(missing_rank_path).ok();
        std::fs::remove_file(path).ok();
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn trained_lora_reloads_into_inference_and_changes_velocity() {
        assert_trained_lora_inference_roundtrip(Device::Cpu, "cpu");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::trained_lora_reloads_into_inference_and_changes_velocity"
        );
    }

    /// A valid Eros/distill adapter must not hide a second selected adapter that contributes no LTX
    /// projection residuals. Before the per-spec accounting in `install_ltx_adapters`, the valid
    /// member made the aggregate `report.applied` nonzero and this mixed stack was silently accepted.
    #[test]
    fn mixed_valid_and_invalid_adapter_stack_rejects_zero_apply_member() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let mut inference = AvDiT::new(
            VarBuilder::from_tensors(weights(&cfg, &dev), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let dir = tempfile::tempdir().unwrap();
        let valid_path = dir.path().join("eros-distill.safetensors");
        let invalid_path = dir.path().join("selected-but-unrelated.safetensors");
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([
                (
                    "transformer_blocks.0.attn1.to_q.lora_A.weight".to_owned(),
                    Tensor::ones((1, cfg.video.inner_dim()), DType::F32, &dev).unwrap(),
                ),
                (
                    "transformer_blocks.0.attn1.to_q.lora_B.weight".to_owned(),
                    Tensor::ones((cfg.video.inner_dim(), 1), DType::F32, &dev).unwrap(),
                ),
            ]),
            &valid_path,
        )
        .unwrap();
        candle_gen::candle_core::safetensors::save(
            &HashMap::from([(
                "unrelated_model.embedding.weight".to_owned(),
                Tensor::ones((2, 2), DType::F32, &dev).unwrap(),
            )]),
            &invalid_path,
        )
        .unwrap();

        let specs = [
            candle_gen::gen_core::AdapterSpec::new(
                valid_path,
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            ),
            candle_gen::gen_core::AdapterSpec::new(
                invalid_path.clone(),
                1.0,
                candle_gen::gen_core::AdapterKind::Lora,
            ),
        ];
        let error = crate::adapters::install_ltx_adapters(&mut inference, &specs)
            .expect_err("every selected adapter must apply at least one projection")
            .to_string();
        assert!(error.contains("selected adapter #2"), "{error}");
        assert!(
            error.contains(invalid_path.file_name().unwrap().to_str().unwrap()),
            "{error}"
        );
        assert!(
            error.contains("applied zero projection residuals"),
            "{error}"
        );
    }

    /// CUDA execution gate for the actual train→save→inference-load path. Ignored by default because
    /// feature-enabled compile runners need not have a GPU; run explicitly on a CUDA host.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "requires a CUDA device"]
    fn trained_lora_reloads_into_inference_and_changes_velocity_cuda() {
        assert_trained_lora_inference_roundtrip(Device::new_cuda(0).unwrap(), "cuda");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::trained_lora_reloads_into_inference_and_changes_velocity_cuda"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn lora_host_and_segments_cover_every_block() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let mut model = AvDiT::new_video_only(
            VarBuilder::from_tensors(weights(&cfg, &dev), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        let mut paths = Vec::new();
        model
            .visit_lora_mut(&mut |linear| {
                paths.push(linear.path().to_string());
                Ok(())
            })
            .unwrap();
        assert_eq!(
            paths.len(),
            8 * cfg.video.num_layers,
            "video-only AvDiT must expose only video attn1/attn2 Q/K/V/O targets: {paths:?}"
        );
        assert!(
            paths.iter().all(|path| !path.contains("audio")),
            "video-only AvDiT must not expose audio or cross-modal LoRA targets: {paths:?}"
        );
        for suffix in LTX_ATTN_TARGETS {
            assert!(paths.iter().any(|path| path.ends_with(suffix)));
        }
        let suffixes = LTX_ATTN_TARGETS.map(str::to_string);
        let set = build_lora_targets(&mut model, &suffixes, 2, 2.0, 7, &dev).unwrap();
        assert_eq!(set.len(), 8 * cfg.video.num_layers);

        let (latent, context, positions) = inputs(&dev);
        let (segmented, dense) = with_op_mode(OpMode::Composable, || {
            let (mut hidden, ctx) = model
                .forward_video_pre_main(&latent, 0.37, &context, &positions)
                .unwrap();
            let segments = model.video_main_block_segments(&ctx).unwrap();
            assert_eq!(segments.len(), cfg.video.num_layers);
            for segment in segments {
                hidden = segment(&[hidden]).unwrap().remove(0);
            }
            let segmented = model.video_velocity_out(&hidden, &ctx).unwrap();
            let dense = model
                .forward_video_only(&latent, 0.37, &context, &positions)
                .unwrap();
            (segmented, dense)
        });
        let diff = (segmented - dense)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert_eq!(diff, 0.0);

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::lora_host_and_segments_cover_every_block"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn backward_reaches_attention_lora_factors() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg();
        let mut model = AvDiT::new_video_only(
            VarBuilder::from_tensors(weights(&cfg, &dev), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        let suffixes = LTX_ATTN_TARGETS.map(str::to_string);
        let set = build_lora_targets(&mut model, &suffixes, 2, 2.0, 7, &dev).unwrap();
        for var in &set.vars {
            var.set(&Tensor::randn(0f32, 0.03f32, var.as_tensor().dims(), &dev).unwrap())
                .unwrap();
        }
        let (latent, context, positions) = inputs(&dev);
        let reference_grads = with_op_mode(OpMode::Composable, || {
            let reference_loss = model
                .forward_video_only(&latent, 0.37, &context, &positions)
                .unwrap()
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap();
            reference_loss.backward().unwrap()
        });
        model.prepare_training().unwrap();
        model
            .prepare_training_positions(Some(&positions), None)
            .unwrap();
        let AvBlocks::Resident(blocks) = &model.blocks else {
            panic!("video-only AvDiT must hold resident blocks");
        };
        assert!(blocks.iter().all(
            |block| block.attn1.training_packs.active() && block.attn2.training_packs.active()
        ));
        let (_loss, grads) = with_op_mode(OpMode::Composable, || {
            let (hidden, ctx) = model
                .forward_video_pre_main(&latent, 0.37, &context, &positions)
                .unwrap();
            let mut segments = model.video_main_block_segments(&ctx).unwrap();
            let model_ref = &model;
            let ctx_ref = &ctx;
            segments.push(Box::new(move |state: &[Tensor]| {
                let loss = model_ref
                    .video_velocity_out(&state[0], ctx_ref)?
                    .to_dtype(DType::F32)?
                    .sqr()?
                    .mean_all()?;
                Ok(vec![loss])
            }));
            checkpointed_backward(&segments, &[hidden.detach()], &set.vars).unwrap()
        });
        let mut nonzero = 0usize;
        for (i, var) in set.vars.iter().enumerate() {
            let grad = grads
                .get(var.as_tensor())
                .unwrap_or_else(|| panic!("LoRA factor {i} has no gradient"));
            let error = (grad - reference_grads.get(var.as_tensor()).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                error < 1e-4,
                "prepared/fused/checkpoint factor {i} gradient {error}"
            );
            let max = grad
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(max.is_finite(), "LoRA factor {i} gradient is not finite");
            if max > 1e-9 {
                nonzero += 1;
            }
        }
        assert_eq!(
            nonzero,
            set.vars.len(),
            "some LoRA factors had zero gradients"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::backward_reaches_attention_lora_factors"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn av_training_host_enumerates_video_audio_cross_modal_and_ff_targets() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg_25();
        let mut model = AvDiT::new(
            VarBuilder::from_tensors(weights(&cfg, &dev), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let suffixes = crate::training::LTX_AV_LORA_TARGETS
            .iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>();
        let set = build_lora_targets(&mut model, &suffixes, 2, 2.0, 23, &dev).unwrap();
        let target_paths = set
            .named_vars()
            .into_iter()
            .map(|(path, _)| path)
            .collect::<Vec<_>>();
        // This catches a regression that enumerates only the old video attn1/attn2 leaves.
        for required in [
            "transformer_blocks.0.attn1.to_q",
            "transformer_blocks.0.audio_attn1.to_q",
            "transformer_blocks.0.audio_to_video_attn.to_q",
            "transformer_blocks.0.video_to_audio_attn.to_q",
            "transformer_blocks.0.ff.net.0.proj",
            "transformer_blocks.0.audio_ff.net.0.proj",
        ] {
            assert!(
                target_paths.iter().any(|path| path.starts_with(required)),
                "missing AV target {required}: {target_paths:?}"
            );
        }
        let (video, video_context, video_positions) = inputs(&dev);
        let audio = Tensor::randn(0f32, 1f32, (1, 2, 8), &dev).unwrap();
        let audio_positions = crate::rope::create_audio_position_grid(2, &dev).unwrap();
        for var in &set.vars {
            var.set(&Tensor::randn(0f32, 0.03f32, var.dims(), &dev).unwrap())
                .unwrap();
        }
        let (reference, reference_grads) = with_op_mode(OpMode::Composable, || {
            let reference = model
                .forward(
                    &video,
                    &audio,
                    0.37,
                    &video_context,
                    &video_context,
                    &video_positions,
                    &audio_positions,
                )
                .unwrap();
            let reference_loss = (reference.0.sqr().unwrap().mean_all().unwrap()
                + reference.1.sqr().unwrap().mean_all().unwrap())
            .unwrap();
            let reference_grads = reference_loss.backward().unwrap();
            (reference, reference_grads)
        });
        model.prepare_training().unwrap();
        model
            .prepare_training_positions(Some(&video_positions), Some(&audio_positions))
            .unwrap();
        let geometry_entries = model.training_rope_entries();
        assert!(geometry_entries > 0);
        model
            .prepare_training_positions(Some(&video_positions), Some(&audio_positions))
            .unwrap();
        assert_eq!(
            model.training_rope_entries(),
            geometry_entries,
            "idempotent bucket preparation"
        );
        let preview_positions = video_positions.affine(1.0, 0.01).unwrap();
        model
            .forward(
                &video,
                &audio,
                0.37,
                &video_context,
                &video_context,
                &preview_positions,
                &audio_positions,
            )
            .unwrap();
        assert_eq!(
            model.training_rope_entries(),
            geometry_entries,
            "preview grids must not accumulate in the dataset cache"
        );
        let ((video_velocity, audio_velocity), grads) = with_op_mode(OpMode::Composable, || {
            let (video_velocity, audio_velocity) = model
                .forward(
                    &video,
                    &audio,
                    0.37,
                    &video_context,
                    &video_context,
                    &video_positions,
                    &audio_positions,
                )
                .unwrap();
            let loss = (video_velocity
                .to_dtype(DType::F32)
                .unwrap()
                .sqr()
                .unwrap()
                .mean_all()
                .unwrap()
                + audio_velocity
                    .to_dtype(DType::F32)
                    .unwrap()
                    .sqr()
                    .unwrap()
                    .mean_all()
                    .unwrap())
            .unwrap();
            let grads = loss.backward().unwrap();
            ((video_velocity, audio_velocity), grads)
        });
        for (expected, actual) in [
            (&reference.0, &video_velocity),
            (&reference.1, &audio_velocity),
        ] {
            let error = (expected - actual)
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap();
            assert!(
                error < 1e-5,
                "AV prepared projection/geometry parity {error}"
            );
        }
        assert!(
            set.vars
                .iter()
                .any(|var| grads.get(var.as_tensor()).is_some()),
            "AV loss must reach installed LoRA factors"
        );
        let mut qk_factors = 0;
        for (name, var) in set.named_vars() {
            if name.contains(".to_q.") || name.contains(".to_k.") {
                let grad = grads
                    .get(var.as_tensor())
                    .unwrap_or_else(|| panic!("{name}: missing Q/K RMS/RoPE/softmax gradient"));
                let magnitude = grad
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(
                    magnitude.is_finite() && magnitude > 0.0,
                    "{name}: {magnitude}"
                );
                let error = (grad - reference_grads.get(var.as_tensor()).unwrap())
                    .unwrap()
                    .abs()
                    .unwrap()
                    .max_all()
                    .unwrap()
                    .to_scalar::<f32>()
                    .unwrap();
                assert!(error < 1e-4, "{name}: packed Q/K gradient {error}");
                qk_factors += 1;
            }
        }
        assert!(qk_factors >= 24, "both factors of Q/K in six AV attentions");
        // Enter the real training loss/mask path, not just a sibling AV forward. This protects
        // first-frame conditioning, active-modality normalization and QLoRA backward together.
        let (masked_loss, masked_grads) = crate::training::production_masked_av_lifecycle(
            &model,
            &video,
            &audio,
            &video_context,
            &video_context,
            &video_positions,
            &audio_positions,
            crate::training::ProductionAvLifecycle::Joint,
        )
        .unwrap();
        assert!(
            masked_loss.is_finite() && masked_loss >= 0.0,
            "{masked_loss}"
        );
        assert!(
            set.vars
                .iter()
                .any(|var| masked_grads.get(var.as_tensor()).is_some()),
            "production masked lifecycle must reach installed LoRA factors"
        );
        let (single_loss, single_grads) = crate::training::production_masked_av_lifecycle(
            &model,
            &video,
            &audio,
            &video_context,
            &video_context,
            &video_positions,
            &audio_positions,
            crate::training::ProductionAvLifecycle::VideoOnly,
        )
        .unwrap();
        assert!(
            single_loss.is_finite() && single_loss >= 0.0,
            "{single_loss}"
        );
        assert!(
            set.vars
                .iter()
                .any(|var| single_grads.get(var.as_tensor()).is_some()),
            "single-active production lifecycle must reach installed LoRA factors"
        );
        let (audio_loss, audio_grads) = crate::training::production_masked_av_lifecycle(
            &model,
            &video,
            &audio,
            &video_context,
            &video_context,
            &video_positions,
            &audio_positions,
            crate::training::ProductionAvLifecycle::AudioOnly,
        )
        .unwrap();
        assert!(audio_loss.is_finite() && audio_loss >= 0.0, "{audio_loss}");
        assert!(
            set.vars
                .iter()
                .any(|var| audio_grads.get(var.as_tensor()).is_some()),
            "audio-only production lifecycle must reach installed LoRA factors"
        );
        let error = crate::training::production_masked_av_lifecycle(
            &model,
            &video,
            &audio,
            &video_context,
            &video_context,
            &video_positions,
            &audio_positions,
            crate::training::ProductionAvLifecycle::ZeroVideoLoss,
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("no active loss tokens"), "{error}");

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::av_training_host_enumerates_video_audio_cross_modal_and_ff_targets"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ltx25_av_qlora_train_shifts_output_and_strictly_reloads() {
        let dev = Device::Cpu;
        let cfg = tiny_cfg_25();
        let map = weights(&cfg, &dev);
        let (video, video_context, video_positions) = inputs(&dev);
        let audio = Tensor::randn(0f32, 1f32, (1, 2, 8), &dev).unwrap();
        let audio_positions = crate::rope::create_audio_position_grid(2, &dev).unwrap();
        let suffixes = crate::training::LTX_AV_LORA_TARGETS
            .iter()
            .map(|value| value.to_string())
            .collect::<Vec<_>>();
        let mut train = AvDiT::new(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let set = build_lora_targets(&mut train, &suffixes, 2, 2.0, 29, &dev).unwrap();
        let (base_video, base_audio) = train
            .forward(
                &video,
                &audio,
                0.37,
                &video_context,
                &video_context,
                &video_positions,
                &audio_positions,
            )
            .unwrap();
        // The optimizer/save/reload lifecycle must use the production AV mask/timestep loss, not
        // a nearby unmasked forward. This crosses the joint branch of `compute_av_loss_grads`.
        let (masked_loss, grads) = crate::training::production_masked_av_lifecycle(
            &train,
            &video,
            &audio,
            &video_context,
            &video_context,
            &video_positions,
            &audio_positions,
            crate::training::ProductionAvLifecycle::Joint,
        )
        .unwrap();
        assert!(
            masked_loss.is_finite() && masked_loss >= 0.0,
            "{masked_loss}"
        );
        let mut optimizer =
            TrainOptimizer::from_config("adamw", set.vars.clone(), 1e-2, 0.0).unwrap();
        optimizer.step(&grads).unwrap();
        let (trained_video, trained_audio) = train
            .forward(
                &video,
                &audio,
                0.37,
                &video_context,
                &video_context,
                &video_positions,
                &audio_positions,
            )
            .unwrap();
        let video_shift = (trained_video.clone() - &base_video)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let audio_shift = (trained_audio.clone() - &base_audio)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            video_shift > 1e-7 || audio_shift > 1e-7,
            "one real AV optimizer step must move a prediction"
        );

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("ltx25_av_lifecycle.safetensors");
        let metadata = HashMap::from([
            ("lora_rank".to_string(), set.rank.to_string()),
            ("lora_alpha".to_string(), set.alpha.to_string()),
            ("family".to_string(), "ltx".to_string()),
            ("baseModel".to_string(), crate::MODEL_25_ID.to_string()),
        ]);
        save_adapter(&set, &metadata, &path).unwrap();
        let file = read_adapter(&path).unwrap();
        assert_eq!(file.meta.get("lora_rank"), Some(&"2".to_string()));
        assert_eq!(file.meta.get("lora_alpha"), Some(&"2".to_string()));
        assert_eq!(file.meta.get("family"), Some(&"ltx".to_string()));
        assert_eq!(
            file.meta.get("baseModel"),
            Some(&crate::MODEL_25_ID.to_string())
        );

        let spec = candle_gen::gen_core::AdapterSpec::new(
            path,
            1.0,
            candle_gen::gen_core::AdapterKind::Lora,
        );
        let mut reloaded =
            AvDiT::new(VarBuilder::from_tensors(map, DType::F32, &dev), &cfg).unwrap();
        crate::adapters::install_ltx25_adapters(&mut reloaded, &[spec]).unwrap();
        let (roundtrip_video, roundtrip_audio) = reloaded
            .forward(
                &video,
                &audio,
                0.37,
                &video_context,
                &video_context,
                &video_positions,
                &audio_positions,
            )
            .unwrap();
        let video_diff = (trained_video - roundtrip_video)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let audio_diff = (trained_audio - roundtrip_audio)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            video_diff < 1e-6 && audio_diff < 1e-6,
            "strict AV adapter reload must reproduce trained predictions"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::ltx25_av_qlora_train_shifts_output_and_strictly_reloads"
        );
    }

    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn m4_unified_graph_two_step_update_and_resume_parity() {
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.video.num_layers = 2;
        let map = weights(&cfg, &dev);
        let suffixes = LTX_ATTN_TARGETS.map(str::to_string);
        let (latent0, context0, positions) = inputs(&dev);
        let (latent1, context1, _) = inputs(&dev);
        let target0 = Tensor::randn(0f32, 1f32, latent0.dims(), &dev).unwrap();
        let target1 = Tensor::randn(0f32, 1f32, latent1.dims(), &dev).unwrap();

        let max_diff = |a: &Tensor, b: &Tensor| -> f32 {
            (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
                .unwrap()
                .abs()
                .unwrap()
                .max_all()
                .unwrap()
                .to_scalar::<f32>()
                .unwrap()
        };

        let snapshot_frozen_bases = |dit: &mut AvDiT| -> Vec<(String, Tensor, Option<Tensor>)> {
            let mut out = Vec::new();
            dit.visit_adaptable_mut(&mut |path, lin| {
                let lora = lin.lora().expect("dense base");
                let base = lora.dense_base().expect("dense base linear");
                assert!(!base.weight().track_op(), "{path}.weight must stay frozen");
                if let Some(bias) = base.bias() {
                    assert!(!bias.track_op(), "{path}.bias must stay frozen");
                }
                out.push((
                    path.to_string(),
                    base.weight().copy().unwrap(),
                    base.bias().map(|b| b.copy().unwrap()),
                ));
                Ok(())
            })
            .unwrap();
            out
        };

        let mut dense = AvDiT::new_video_only(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        let dense_set = build_lora_targets(&mut dense, &suffixes, 2, 2.0, 41, &dev).unwrap();
        let frozen_before = snapshot_frozen_bases(&mut dense);

        let mut ckpt = AvDiT::new_video_only(
            VarBuilder::from_tensors(map.clone(), DType::F32, &dev),
            &cfg.video,
        )
        .unwrap();
        let ckpt_set = build_lora_targets(&mut ckpt, &suffixes, 2, 2.0, 41, &dev).unwrap();

        // Exact trainable parameter surface: only video attn1/attn2 {to_q, to_k, to_v, to_out.0}.
        let expected_targets: Vec<String> = (0..cfg.video.num_layers)
            .flat_map(|i| {
                ["attn1", "attn2"].into_iter().flat_map(move |attn| {
                    LTX_ATTN_TARGETS.into_iter().flat_map(move |leaf| {
                        [
                            format!("transformer_blocks.{i}.{attn}.{leaf}.lora_A.weight"),
                            format!("transformer_blocks.{i}.{attn}.{leaf}.lora_B.weight"),
                        ]
                    })
                })
            })
            .collect();
        let actual_targets: Vec<String> = dense_set
            .named_vars()
            .into_iter()
            .map(|(name, _)| name)
            .collect();
        assert_eq!(actual_targets, expected_targets);

        // Video-only AvDiT cleanly refuses audio/joint AV forwards.
        let dummy_audio = Tensor::zeros((1, 2, 8), DType::F32, &dev).unwrap();
        let dummy_audio_grid = crate::rope::create_audio_position_grid(2, &dev).unwrap();
        assert!(dense
            .forward(
                &latent0,
                &dummy_audio,
                0.37,
                &context0,
                &context0,
                &positions,
                &dummy_audio_grid,
            )
            .is_err());
        assert!(dense
            .forward_audio_only(&dummy_audio, 0.37, &context0, &dummy_audio_grid)
            .is_err());

        let mut opt_dense =
            TrainOptimizer::from_config("adamw", dense_set.vars.clone(), 1e-2, 0.01).unwrap();
        let mut opt_ckpt =
            TrainOptimizer::from_config("adamw", ckpt_set.vars.clone(), 1e-2, 0.01).unwrap();

        let step_dense = |dit: &AvDiT, x: &Tensor, c: &Tensor, t: &Tensor, sigma: f64| {
            with_op_mode(OpMode::Composable, || {
                let v = dit.forward_video_only(x, sigma, c, &positions).unwrap();
                let loss = (v.to_dtype(DType::F32).unwrap() - t)
                    .unwrap()
                    .sqr()
                    .unwrap()
                    .mean_all()
                    .unwrap();
                loss.backward().unwrap()
            })
        };
        let step_ckpt = |dit: &AvDiT,
                         vars: &[candle_gen::candle_core::Var],
                         x: &Tensor,
                         c: &Tensor,
                         t: &Tensor,
                         sigma: f64| {
            with_op_mode(OpMode::Composable, || {
                let (hidden, ctx) = dit.forward_video_pre_main(x, sigma, c, &positions).unwrap();
                let mut segs = dit.video_main_block_segments(&ctx).unwrap();
                let t = t.clone();
                let ctx_ref = &ctx;
                segs.push(Box::new(move |state: &[Tensor]| {
                    let v = dit.video_velocity_out(&state[0], ctx_ref)?;
                    let loss = (v.to_dtype(DType::F32)? - &t)?.sqr()?.mean_all()?;
                    Ok(vec![loss])
                }));
                checkpointed_backward(&segs, &[hidden.detach()], vars)
                    .unwrap()
                    .1
            })
        };

        let init_vars: Vec<Tensor> = dense_set
            .vars
            .iter()
            .map(|v| v.as_tensor().copy().unwrap())
            .collect();

        // Step 1
        let g1_dense = step_dense(&dense, &latent0, &context0, &target0, 0.37);
        let g1_ckpt = step_ckpt(&ckpt, &ckpt_set.vars, &latent0, &context0, &target0, 0.37);
        for i in 0..dense_set.vars.len() {
            if let (Some(a), Some(b)) = (
                g1_dense.get(dense_set.vars[i].as_tensor()),
                g1_ckpt.get(ckpt_set.vars[i].as_tensor()),
            ) {
                assert!(max_diff(a, b) < 1e-5, "step 1 dense vs ckpt grad {i}");
            }
        }
        opt_dense.step(&g1_dense).unwrap();
        opt_ckpt.step(&g1_ckpt).unwrap();

        // Save resume snapshot after step 1 and restore into a fresh AvDiT + fresh optimizer.
        let resume_dir = tempfile::tempdir().unwrap();
        let train_cfg = TrainingConfig::default();
        let resume_path = save_resume(
            resume_dir.path(),
            "ltx_m4",
            1,
            1,
            &opt_dense,
            &dense_set,
            &train_cfg,
            "m4-unified-fingerprint",
        )
        .unwrap();

        let mut resumed =
            AvDiT::new_video_only(VarBuilder::from_tensors(map, DType::F32, &dev), &cfg.video)
                .unwrap();
        let resumed_set = build_lora_targets(&mut resumed, &suffixes, 2, 2.0, 999, &dev).unwrap();
        let mut opt_resumed =
            TrainOptimizer::from_config("adamw", resumed_set.vars.clone(), 1e-2, 0.01).unwrap();
        let meta = load_resume(
            &resume_path,
            &mut opt_resumed,
            &resumed_set,
            &train_cfg,
            "m4-unified-fingerprint",
        )
        .unwrap();
        assert_eq!((meta.step, meta.update_idx), (1, 1));

        // Step 2: uninterrupted dense, checkpointed, and resumed must match.
        let g2_dense = step_dense(&dense, &latent1, &context1, &target1, 0.61);
        let g2_ckpt = step_ckpt(&ckpt, &ckpt_set.vars, &latent1, &context1, &target1, 0.61);
        let g2_resumed = step_dense(&resumed, &latent1, &context1, &target1, 0.61);
        for i in 0..dense_set.vars.len() {
            let gd = g2_dense.get(dense_set.vars[i].as_tensor()).unwrap();
            let gc = g2_ckpt.get(ckpt_set.vars[i].as_tensor()).unwrap();
            let gr = g2_resumed.get(resumed_set.vars[i].as_tensor()).unwrap();
            assert!(max_diff(gd, gc) < 1e-5, "step 2 dense vs ckpt grad {i}");
            assert!(max_diff(gd, gr) < 1e-6, "step 2 dense vs resumed grad {i}");
        }
        opt_dense.step(&g2_dense).unwrap();
        opt_ckpt.step(&g2_ckpt).unwrap();
        opt_resumed.step(&g2_resumed).unwrap();

        let mut max_move = 0f32;
        for (i, init) in init_vars.iter().enumerate() {
            let d = dense_set.vars[i].as_tensor();
            let c = ckpt_set.vars[i].as_tensor();
            let r = resumed_set.vars[i].as_tensor();
            assert!(max_diff(d, c) < 1e-5, "final dense vs ckpt var {i}");
            assert!(max_diff(d, r) < 1e-6, "final dense vs resumed var {i}");
            max_move = max_move.max(max_diff(init, d));
        }
        assert!(max_move > 1e-4, "2 AdamW steps must move LoRA vars");

        let fwd_dense = with_op_mode(OpMode::Composable, || {
            dense
                .forward_video_only(&latent0, 0.37, &context0, &positions)
                .unwrap()
        });
        let fwd_resumed = with_op_mode(OpMode::Composable, || {
            resumed
                .forward_video_only(&latent0, 0.37, &context0, &positions)
                .unwrap()
        });
        assert!(max_diff(&fwd_dense, &fwd_resumed) < 1e-6);

        // Frozen base weights remain unchanged after 2 AdamW steps.
        let frozen_after = snapshot_frozen_bases(&mut dense);
        assert_eq!(frozen_before.len(), frozen_after.len());
        for ((p0, w0, b0), (p1, w1, b1)) in frozen_before.iter().zip(frozen_after.iter()) {
            assert_eq!(p0, p1);
            assert_eq!(max_diff(w0, w1), 0.0, "frozen weight {p0} moved");
            if let (Some(b0), Some(b1)) = (b0, b1) {
                assert_eq!(max_diff(b0, b1), 0.0, "frozen bias {p0} moved");
            }
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::m4_unified_graph_two_step_update_and_resume_parity"
        );
    }

    /// Tiny synthetic LTX-2.3 resident-vs-optimized parity proof (`SW-7441` AC2):
    /// compares resident unbounded LTX-2.3 (`use_keyframes_abs_pos_embedding = false`) AvDiT
    /// against staged text-conditioning drop+sync before DiT allocation + windowed block streaming
    /// (`LtxBlockStream`, window=1) + chunked attention (`attn_budget = 16`).
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn ltx_2_3_resident_vs_optimized_s_d_a_t_and_staged_te_parity() {
        let dev = Device::Cpu;
        let mut cfg = tiny_cfg();
        cfg.video.num_layers = 2;
        assert!(!cfg.video.use_keyframes_abs_pos_embedding, "LTX-2.3 config");
        let wmap = weights(&cfg, &dev);

        let (v_lat, v_ctx_src, v_pos) = inputs(&dev);
        let a_lat = Tensor::randn(0f32, 1f32, (1, 2, 8), &dev).unwrap();
        let a_ctx_src = Tensor::randn(0f32, 1f32, (1, 3, 12), &dev).unwrap();
        let a_pos = Tensor::from_vec(vec![0f32, 1.0, 1.0, 2.0], (1, 1, 2, 2), &dev).unwrap();

        // Resident path: TE context producer and resident unbounded AvDiT coexist.
        let te_proj_w = Tensor::randn(0f32, 0.1f32, (12, 12), &dev).unwrap();
        let res_v_ctx = v_ctx_src.broadcast_matmul(&te_proj_w).unwrap();
        let res_a_ctx = a_ctx_src.broadcast_matmul(&te_proj_w).unwrap();
        let res_dit = AvDiT::new(
            VarBuilder::from_tensors(wmap.clone(), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        assert!(!res_dit.is_block_streamed());
        let (res_v, res_a) = res_dit
            .forward(&v_lat, &a_lat, 0.5, &res_v_ctx, &res_a_ctx, &v_pos, &a_pos)
            .unwrap();

        // Optimized S+D+A+T + staged TE path:
        // Phase 1: encode conditioning -> explicitly drop TE weights + synchronize BEFORE AvDiT.
        let (opt_v_ctx, opt_a_ctx) = {
            let staged_te = te_proj_w;
            let v_ctx = v_ctx_src.broadcast_matmul(&staged_te).unwrap();
            let a_ctx = a_ctx_src.broadcast_matmul(&staged_te).unwrap();
            drop(staged_te);
            let exec = candle_gen::exec_policy::CandleExecPolicy::new(dev.clone());
            candle_gen::gen_core::exec_policy::ExecPolicy::synchronize(&exec).unwrap();
            (v_ctx, a_ctx)
        };
        // Phase 2: build block-streamed LTX-2.3 AvDiT (window=1, chunked attention).
        let vb_opt = VarBuilder::from_tensors(wmap, DType::F32, &dev);
        let stream =
            crate::residency::LtxBlockStream::new(vb_opt.clone(), cfg.clone(), &[]).unwrap();
        let mut opt_dit = AvDiT::new_block_streamed(vb_opt, &cfg, stream).unwrap();
        assert!(opt_dit.is_block_streamed());
        opt_dit.set_transformer_window(1).unwrap();
        opt_dit.set_attention_budget(16);

        crate::residency::reset_block_stream_diagnostics();
        let (opt_v, opt_a) = opt_dit
            .forward(&v_lat, &a_lat, 0.5, &opt_v_ctx, &opt_a_ctx, &v_pos, &a_pos)
            .unwrap();
        let diag = crate::residency::block_stack_diagnostics();
        assert_eq!(diag.windows_opened, cfg.video.num_layers as u64);
        assert_eq!(diag.blocks_materialized, cfg.video.num_layers as u64);

        let v_diff = (&res_v - &opt_v)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        let a_diff = (&res_a - &opt_a)
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap();
        assert!(
            v_diff < 1e-5 && a_diff < 1e-5,
            "Candle LTX-2.3 resident vs S+D+A+T + staged TE diff: video={v_diff:.3e}, audio={a_diff:.3e}"
        );

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::ltx_2_3_resident_vs_optimized_s_d_a_t_and_staged_te_parity"
        );
    }

    fn nag_max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        (a.to_dtype(DType::F32).unwrap() - b.to_dtype(DType::F32).unwrap())
            .unwrap()
            .abs()
            .unwrap()
            .max_all()
            .unwrap()
            .to_scalar::<f32>()
            .unwrap()
    }

    fn nag_rows(t: &Tensor, rows: std::ops::Range<usize>) -> Tensor {
        t.narrow(1, rows.start, rows.len()).unwrap()
    }

    /// The linear two-branch NAG regime (alpha 1, tau at its ceiling so no row clamps): guided =
    /// pos + phi*(pos - neg).
    fn linear_nag(phi: f32, alpha: f32) -> candle_gen::gen_core::NagConfig {
        candle_gen::gen_core::NagConfig {
            negative_prompt: "static, blurry".into(),
            phi,
            tau: 20.0,
            alpha,
        }
    }

    /// SW-7522 AC2 on the Candle LTX AudioVideo DiT, weight-free (tiny synthetic f32 weights):
    ///
    /// 1. The video text cross-attention through the shared NAG op guides exactly the target video
    ///    rows (two-branch oracle, phi 0.5: 1.5*pos - 0.5*neg) and returns the positive-only result on the shared conditioning
    ///    rows.
    /// 2. In a whole joint forward over a conditioned token state (an in-place first frame, two
    ///    generated rows, an appended IC/control clip row and a DFR generated-keyframe slot), only
    ///    the generated rows and the slot move; the conditioning rows keep the unguided velocity.
    /// 3. Audio is never guided: with the cross-modal attention isolated, the audio velocity is
    ///    bit-identical with NAG on (it changes otherwise only through V2A reading guided video).
    /// 4. The video-only (DFR tile / dev video) and uniform-sigma text-to-video forwards guide too.
    /// 5. phi 0 and alpha 0 are bit-identical to no NAG on every forward.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn video_text_nag_guides_only_generated_video_rows_not_audio_or_conditioning() {
        use crate::conditioning::VideoTokenState;
        use candle_gen::gen_core::nag::NagSpan;

        let dev = Device::Cpu;
        let cfg = tiny_cfg_25();
        let dit = AvDiT::new(
            VarBuilder::from_tensors(weights(&cfg, &dev), DType::F32, &dev),
            &cfg,
        )
        .unwrap();
        let scales = ScaleContext::new();

        // 1. The attention call itself.
        let AvBlocks::Resident(blocks) = &dit.blocks else {
            panic!("resident tiny AvDiT");
        };
        let attn2 = &blocks[0].attn2;
        let x = Tensor::randn(0f32, 1f32, (1, 4, 12), &dev).unwrap();
        let positive = Tensor::randn(0f32, 1f32, (1, 3, 12), &dev).unwrap();
        let negative = Tensor::randn(0f32, 1f32, (1, 2, 12), &dev).unwrap();
        let rows = [NagSpan::shared(1), NagSpan::target(2), NagSpan::shared(1)];
        let layout = gen_core_ltx::nag::video_text_nag_layout(&rows, 3, 2).unwrap();
        let config = linear_nag(0.5, 1.0);
        let call = VideoTextNag {
            context: &negative,
            layout: &layout,
            config: &config,
        };
        let positive_only =
            __model_proof_output!(attn2.forward(&x, Some(&positive), None, None, &scales)).unwrap();
        let negative_only = attn2
            .forward(&x, Some(&negative), None, None, &scales)
            .unwrap();
        let guided =
            __model_proof_output!(attn2.forward_nag(&x, &positive, &call, &negative, &scales))
                .unwrap();
        let oracle = ((&positive_only * 1.5).unwrap() - (&negative_only * 0.5).unwrap()).unwrap();
        assert!(
            nag_max_abs_diff(&nag_rows(&guided, 1..3), &nag_rows(&oracle, 1..3)) < 1e-4,
            "target rows follow the two-branch oracle"
        );
        assert!(nag_max_abs_diff(&nag_rows(&guided, 1..3), &nag_rows(&positive_only, 1..3)) > 1e-3);
        for shared in [0..1, 3..4] {
            assert!(
                nag_max_abs_diff(
                    &nag_rows(&guided, shared.clone()),
                    &nag_rows(&positive_only, shared)
                ) < 1e-5,
                "conditioning rows keep the positive-only result"
            );
        }

        // 2./3. A whole joint forward over a conditioned token state.
        let sigma = 0.6f32;
        let mask = Tensor::from_vec(vec![0f32, 1., 1., 0., 1.], (1, 5, 1), &dev).unwrap();
        let state = VideoTokenState {
            latent: Tensor::randn(0f32, 1f32, (1, 5, 8), &dev).unwrap(),
            clean_latent: Tensor::zeros((1, 5, 8), DType::F32, &dev).unwrap(),
            denoise_mask: mask.clone(),
            positions: Tensor::from_vec(
                vec![
                    0f32, 1., 1., 2., 1., 2., 0., 1., 2., 3., // time
                    0., 1., 0., 1., 0., 1., 0., 1., 0., 1., // height
                    0., 1., 1., 2., 0., 1., 1., 2., 0., 1., // width
                ],
                (1, 3, 5, 2),
                &dev,
            )
            .unwrap(),
            target_tokens: 3,
            keyframes_mask: Some(
                Tensor::from_vec(vec![0f32, 0., 0., 0., 1.], (1, 5, 1), &dev).unwrap(),
            ),
            generated_keyframe_layout: Some(gen_core_ltx::ltx_dfr::GeneratedKeyframeLayout {
                pixel_frame_indices: vec![8],
                tokens_per_keyframe: 1,
                first_token: 4,
            }),
        };
        let state_rows = video_nag_rows_for_state(&state).unwrap();
        assert_eq!(
            state_rows,
            vec![
                NagSpan::shared(1),
                NagSpan::target(2),
                NagSpan::shared(1),
                NagSpan::target(1),
            ]
        );
        let video_timesteps = (mask.squeeze(2).unwrap() * sigma as f64).unwrap();
        let audio = Tensor::randn(0f32, 1f32, (1, 2, 8), &dev).unwrap();
        let audio_grid = Tensor::from_vec(vec![0f32, 1., 1., 2.], (1, 1, 2, 2), &dev).unwrap();
        let video_ctx = Tensor::randn(0f32, 1f32, (1, 3, 12), &dev).unwrap();
        let audio_ctx = Tensor::randn(0f32, 1f32, (1, 3, 12), &dev).unwrap();
        let negative_ctx = Tensor::randn(0f32, 1f32, (1, 2, 12), &dev).unwrap();
        let prepared = dit
            .prepare_rope(&state.latent, &audio, &state.positions, &audio_grid)
            .unwrap();
        let joint = |perturbation: &AvPerturbation, text: Option<&LtxNagText>| {
            dit.forward_conditioned_prepared_controlled(
                &state.latent,
                &audio,
                &video_timesteps,
                sigma as f64,
                &video_ctx,
                &audio_ctx,
                &state.positions,
                &audio_grid,
                state.keyframes_mask.as_ref(),
                &prepared,
                perturbation,
                &scales,
                text.map(|text| LtxVideoNag {
                    text,
                    rows: &state_rows,
                }),
            )
        };
        let on_text = LtxNagText::new(negative_ctx.clone(), linear_nag(4.0, 0.25));
        let (plain_v, plain_a) = joint(&AvPerturbation::none(), None).unwrap();
        let (guided_v, guided_a) = joint(&AvPerturbation::none(), Some(&on_text)).unwrap();
        for target in [1..3, 4..5] {
            assert!(
                nag_max_abs_diff(
                    &nag_rows(&guided_v, target.clone()),
                    &nag_rows(&plain_v, target)
                ) > 1e-4,
                "generated rows and the generated-keyframe slot are guided"
            );
        }
        for shared in [0..1, 3..4] {
            assert!(
                nag_max_abs_diff(
                    &nag_rows(&guided_v, shared.clone()),
                    &nag_rows(&plain_v, shared)
                ) < 1e-5,
                "first-frame and appended control rows are not guided"
            );
        }
        // Audio only hears guided video through V2A; isolated, it is untouched.
        assert!(nag_max_abs_diff(&guided_a, &plain_a) > 0.0);
        let isolated = AvPerturbation::modality_isolated();
        let (_, iso_plain_a) = joint(&isolated, None).unwrap();
        let (iso_guided_v, iso_guided_a) = joint(&isolated, Some(&on_text)).unwrap();
        assert_eq!(
            nag_max_abs_diff(&iso_guided_a, &iso_plain_a),
            0.0,
            "audio tokens are never guided"
        );
        assert!(nag_max_abs_diff(&nag_rows(&iso_guided_v, 1..3), &nag_rows(&plain_v, 1..3)) > 0.0);

        // 4. The video-only conditioned forward (DFR tiles, dev video) and uniform t2v.
        let video_only = |text: Option<&LtxNagText>| {
            dit.forward_video_only_conditioned_controlled(
                &state.latent,
                &video_timesteps,
                &video_ctx,
                &state.positions,
                state.keyframes_mask.as_ref(),
                &AvPerturbation::none(),
                &scales,
                text.map(|text| LtxVideoNag {
                    text,
                    rows: &state_rows,
                }),
            )
            .unwrap()
        };
        let vo_plain = video_only(None);
        let vo_guided = video_only(Some(&on_text));
        assert!(nag_max_abs_diff(&nag_rows(&vo_guided, 1..3), &nag_rows(&vo_plain, 1..3)) > 1e-4);
        assert!(nag_max_abs_diff(&nag_rows(&vo_guided, 0..1), &nag_rows(&vo_plain, 0..1)) < 1e-5);
        let t2v_latent = Tensor::randn(0f32, 1f32, (1, 2, 8), &dev).unwrap();
        let t2v_grid = Tensor::from_vec(
            vec![0f32, 1., 1., 2., 0., 1., 0., 1., 0., 1., 1., 2.],
            (1, 3, 2, 2),
            &dev,
        )
        .unwrap();
        let t2v_rope = dit
            .prepare_rope(&t2v_latent, &audio, &t2v_grid, &audio_grid)
            .unwrap();
        let t2v = |text: Option<&LtxNagText>| {
            dit.forward_prepared(
                &t2v_latent,
                &audio,
                0.7,
                &video_ctx,
                &audio_ctx,
                &t2v_grid,
                &audio_grid,
                &t2v_rope,
                &scales,
                text,
            )
            .unwrap()
        };
        let (t2v_plain, _) = t2v(None);
        let (t2v_guided, _) = t2v(Some(&on_text));
        assert!(nag_max_abs_diff(&t2v_guided, &t2v_plain) > 1e-4);

        // 5. The exact bypass.
        for off in [linear_nag(0.0, 0.25), linear_nag(4.0, 0.0)] {
            let off = LtxNagText::new(negative_ctx.clone(), off);
            let (off_v, off_a) = joint(&AvPerturbation::none(), Some(&off)).unwrap();
            assert_eq!(nag_max_abs_diff(&off_v, &plain_v), 0.0);
            assert_eq!(nag_max_abs_diff(&off_a, &plain_a), 0.0);
            assert_eq!(nag_max_abs_diff(&video_only(Some(&off)), &vo_plain), 0.0);
            assert_eq!(nag_max_abs_diff(&t2v(Some(&off)).0, &t2v_plain), 0.0);
        }

        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::tests::video_text_nag_guides_only_generated_video_rows_not_audio_or_conditioning"
        );
    }
}

/// `4·scale-shift + 1·gate` cross-modal adaLN values from the pre-split tables → `(scale_a2v,
/// shift_a2v, scale_v2a, shift_v2a, gate)`.
fn av_ca_ada(
    ss_table: &Tensor,
    gate_table: &Tensor,
    ss_ts: &Tensor,
    gate_ts: &Tensor,
) -> Result<(Tensor, Tensor, Tensor, Tensor, Tensor)> {
    let ss = ada_values(ss_table, ss_ts, 0, 4)?;
    let g = ada_values(gate_table, gate_ts, 0, 1)?;
    Ok((
        ss[0].clone(),
        ss[1].clone(),
        ss[2].clone(),
        ss[3].clone(),
        g[0].clone(),
    ))
}

/// Attention-level controls for one AV-DiT evaluation.
///
/// STG bypasses only the self-attention calls at selected blocks.  Text cross-attention and both
/// feed-forward paths remain live.  Modality isolation is complementary: it bypasses A2V and V2A
/// calls at every block while retaining self/text/FF processing.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct AvPerturbation {
    skip_self_blocks: Vec<usize>,
    isolate_modalities: bool,
}

impl AvPerturbation {
    pub(crate) fn none() -> Self {
        Self {
            skip_self_blocks: Vec::new(),
            isolate_modalities: false,
        }
    }

    pub(crate) fn stg(skip_self_blocks: impl AsRef<[usize]>) -> Self {
        Self {
            skip_self_blocks: skip_self_blocks.as_ref().to_vec(),
            isolate_modalities: false,
        }
    }

    pub(crate) fn modality_isolated() -> Self {
        Self {
            skip_self_blocks: Vec::new(),
            isolate_modalities: true,
        }
    }

    #[cfg(test)]
    fn attention_plan(&self, block_index: usize) -> AvAttentionPlan {
        AvAttentionPlan {
            run_self: !self.skip_self_blocks.contains(&block_index),
            run_cross_modal: !self.isolate_modalities,
        }
    }

    fn to_block_stack_policy(
        &self,
    ) -> (
        candle_gen::block_stack::BranchKind,
        candle_gen::block_stack::BlockPerturbationPolicy,
    ) {
        use candle_gen::block_stack::{BlockPerturbationPolicy, BranchKind, BranchSet};
        match (self.skip_self_blocks.is_empty(), self.isolate_modalities) {
            (true, false) => (BranchKind::Cond, BlockPerturbationPolicy::Disabled),
            (false, false) => (
                BranchKind::Stg,
                BlockPerturbationPolicy::StgSkipSelf {
                    layers: self.skip_self_blocks.clone(),
                    branches: BranchSet::STG,
                },
            ),
            (true, true) => (
                BranchKind::ModalityIsolated,
                BlockPerturbationPolicy::ModalityIsolated {
                    branches: BranchSet::MODALITY_ISOLATED,
                },
            ),
            (false, true) => (
                BranchKind::Stg,
                BlockPerturbationPolicy::StgAndModalityIsolated {
                    layers: self.skip_self_blocks.clone(),
                    branches: BranchSet::STG,
                },
            ),
        }
    }
}

/// The two attention families the dev path is allowed to bypass.  Text cross-attention and
/// feed-forward are intentionally not represented, making a whole-block skip unrepresentable.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct AvAttentionPlan {
    run_self: bool,
    run_cross_modal: bool,
}

/// Audio and bidirectional cross-modal branches of an [`AvBlock`]. Omitted by
/// [`AvBlock::load_video_only`] so video-only LTX-2.3 training never materializes audio/cross-modal
/// weights or exposes dead audio LoRA targets.
struct AvBlockAudio {
    a_attn1: Attention,
    a_attn2: Attention,
    a_ff: FeedForward,
    a_sst: Tensor, // (9, 2048)
    a_pst: Tensor, // (2, 2048)
    a2v: Attention,
    v2a: Attention,
    ca_audio_ss: Tensor,   // (4, 2048)
    ca_audio_gate: Tensor, // (1, 2048)
    ca_video_ss: Tensor,   // (4, 4096)
    ca_video_gate: Tensor, // (1, 4096)
}

/// One AudioVideo transformer block (`BasicAVTransformerBlock`).
pub(crate) struct AvBlock {
    attn1: Attention,
    attn2: Attention,
    ff: FeedForward,
    v_sst: Tensor, // (9, 4096)
    v_pst: Tensor, // (2, 4096)
    audio: Option<AvBlockAudio>,
    eps: f64,
}

impl AvBlockAudio {
    fn base_weight_bytes(&self) -> u64 {
        self.a_attn1
            .base_weight_bytes()
            .saturating_add(self.a_attn2.base_weight_bytes())
            .saturating_add(self.a_ff.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.a_sst))
            .saturating_add(tensor_bytes(&self.a_pst))
            .saturating_add(self.a2v.base_weight_bytes())
            .saturating_add(self.v2a.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.ca_audio_ss))
            .saturating_add(tensor_bytes(&self.ca_audio_gate))
            .saturating_add(tensor_bytes(&self.ca_video_ss))
            .saturating_add(tensor_bytes(&self.ca_video_gate))
    }

    fn stage_to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            a_attn1: self.a_attn1.stage_to_device(device)?,
            a_attn2: self.a_attn2.stage_to_device(device)?,
            a_ff: self.a_ff.stage_to_device(device)?,
            a_sst: self.a_sst.to_device(device)?,
            a_pst: self.a_pst.to_device(device)?,
            a2v: self.a2v.stage_to_device(device)?,
            v2a: self.v2a.stage_to_device(device)?,
            ca_audio_ss: self.ca_audio_ss.to_device(device)?,
            ca_audio_gate: self.ca_audio_gate.to_device(device)?,
            ca_video_ss: self.ca_video_ss.to_device(device)?,
            ca_video_gate: self.ca_video_gate.to_device(device)?,
        })
    }

    fn offload_base_to_host(&mut self) -> Result<()> {
        self.a_attn1.offload_base_to_host()?;
        self.a_attn2.offload_base_to_host()?;
        self.a_ff.offload_base_to_host()?;
        self.a_sst = self.a_sst.to_device(&Device::Cpu)?;
        self.a_pst = self.a_pst.to_device(&Device::Cpu)?;
        self.a2v.offload_base_to_host()?;
        self.v2a.offload_base_to_host()?;
        self.ca_audio_ss = self.ca_audio_ss.to_device(&Device::Cpu)?;
        self.ca_audio_gate = self.ca_audio_gate.to_device(&Device::Cpu)?;
        self.ca_video_ss = self.ca_video_ss.to_device(&Device::Cpu)?;
        self.ca_video_gate = self.ca_video_gate.to_device(&Device::Cpu)?;
        Ok(())
    }
}

impl SwappableBlock for AvBlock {
    fn base_weight_bytes(&self) -> u64 {
        self.attn1
            .base_weight_bytes()
            .saturating_add(self.attn2.base_weight_bytes())
            .saturating_add(self.ff.base_weight_bytes())
            .saturating_add(tensor_bytes(&self.v_sst))
            .saturating_add(tensor_bytes(&self.v_pst))
            .saturating_add(
                self.audio
                    .as_ref()
                    .map_or(0, AvBlockAudio::base_weight_bytes),
            )
    }

    fn stage_to_device(&self, device: &Device) -> candle_gen::Result<Self> {
        Ok(Self {
            attn1: self.attn1.stage_to_device(device)?,
            attn2: self.attn2.stage_to_device(device)?,
            ff: self.ff.stage_to_device(device)?,
            v_sst: self.v_sst.to_device(device)?,
            v_pst: self.v_pst.to_device(device)?,
            audio: self
                .audio
                .as_ref()
                .map(|a| a.stage_to_device(device))
                .transpose()?,
            eps: self.eps,
        })
    }

    fn offload_base_to_host(&mut self) -> candle_gen::Result<()> {
        self.attn1.offload_base_to_host()?;
        self.attn2.offload_base_to_host()?;
        self.ff.offload_base_to_host()?;
        self.v_sst = self.v_sst.to_device(&Device::Cpu)?;
        self.v_pst = self.v_pst.to_device(&Device::Cpu)?;
        if let Some(a) = &mut self.audio {
            a.offload_base_to_host()?;
        }
        Ok(())
    }
}

impl AvBlock {
    pub(crate) fn load(vb: VarBuilder, cfg: &AvConfig) -> Result<Self> {
        let eps = cfg.video.norm_eps;
        let (vh, vdh) = (cfg.video.num_heads, cfg.video.head_dim);
        let (ah, adh) = (cfg.audio_heads, cfg.audio_head_dim);
        let bf = |k: &str| -> Result<Tensor> { vb.get_unchecked(k)?.to_dtype(vb.dtype()) };
        // Split a (5, dim) cross table → 4-row scale-shift + 1-row gate.
        let split = |key: &str| -> Result<(Tensor, Tensor)> {
            let t = bf(key)?;
            Ok((t.narrow(0, 0, 4)?, t.narrow(0, 4, 1)?))
        };
        let (ca_audio_ss, ca_audio_gate) = split("scale_shift_table_a2v_ca_audio")?;
        let (ca_video_ss, ca_video_gate) = split("scale_shift_table_a2v_ca_video")?;
        Ok(Self {
            attn1: Attention::load_with_dims(vb.pp("attn1"), vh, vdh, eps)?,
            attn2: Attention::load_with_dims(vb.pp("attn2"), vh, vdh, eps)?,
            ff: FeedForward::load(vb.pp("ff"), cfg.video.ff_bias)?,
            v_sst: bf("scale_shift_table")?,
            v_pst: bf("prompt_scale_shift_table")?,
            audio: Some(AvBlockAudio {
                a_attn1: Attention::load_with_dims(vb.pp("audio_attn1"), ah, adh, eps)?,
                a_attn2: Attention::load_with_dims(vb.pp("audio_attn2"), ah, adh, eps)?,
                a_ff: FeedForward::load(vb.pp("audio_ff"), cfg.audio_ff_bias)?,
                a_sst: bf("audio_scale_shift_table")?,
                a_pst: bf("audio_prompt_scale_shift_table")?,
                a2v: Attention::load_with_dims(vb.pp("audio_to_video_attn"), ah, adh, eps)?,
                v2a: Attention::load_with_dims(vb.pp("video_to_audio_attn"), ah, adh, eps)?,
                ca_audio_ss,
                ca_audio_gate,
                ca_video_ss,
                ca_video_gate,
            }),
            eps,
        })
    }

    pub(crate) fn load_video_only(vb: VarBuilder, cfg: &TransformerConfig) -> Result<Self> {
        let eps = cfg.norm_eps;
        let (vh, vdh) = (cfg.num_heads, cfg.head_dim);
        let bf = |k: &str| -> Result<Tensor> { vb.get_unchecked(k)?.to_dtype(vb.dtype()) };
        Ok(Self {
            attn1: Attention::load_with_dims(vb.pp("attn1"), vh, vdh, eps)?,
            attn2: Attention::load_with_dims(vb.pp("attn2"), vh, vdh, eps)?,
            ff: FeedForward::load(vb.pp("ff"), cfg.ff_bias)?,
            v_sst: bf("scale_shift_table")?,
            v_pst: bf("prompt_scale_shift_table")?,
            audio: None,
            eps,
        })
    }

    fn require_audio(&self) -> Result<&AvBlockAudio> {
        self.audio.as_ref().ok_or_else(|| {
            candle_gen::candle_core::Error::Msg(
                "ltx: audio/joint AV block forward called on a video-only AvBlock".into(),
            )
        })
    }

    /// Visit the complete LTX-2.3 AudioVideo block adapter surface. The official Eros distill LoRA
    /// includes feed-forward, gated attention, audio, and cross-modal projections in addition to
    /// the video attention leaves emitted by SceneWorks' native trainer.
    fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        self.attn1.visit_adaptable_mut(f)?;
        self.attn2.visit_adaptable_mut(f)?;
        self.ff.visit_adaptable_mut(f)?;
        if let Some(audio) = &mut self.audio {
            audio.a_attn1.visit_adaptable_mut(f)?;
            audio.a_attn2.visit_adaptable_mut(f)?;
            audio.a_ff.visit_adaptable_mut(f)?;
            audio.a2v.visit_adaptable_mut(f)?;
            audio.v2a.visit_adaptable_mut(f)?;
        }
        Ok(())
    }

    fn visit_lora_mut(&mut self, f: &mut dyn FnMut(&mut LoraLinear) -> Result<()>) -> Result<()> {
        let full_av = self.audio.is_some();
        self.attn1.visit_lora_mut(full_av, f)?;
        self.attn2.visit_lora_mut(full_av, f)?;
        if let Some(audio) = &mut self.audio {
            self.ff.visit_lora_mut(f)?;
            audio.a_attn1.visit_lora_mut(true, f)?;
            audio.a_attn2.visit_lora_mut(true, f)?;
            audio.a_ff.visit_lora_mut(f)?;
            audio.a2v.visit_lora_mut(true, f)?;
            audio.v2a.visit_lora_mut(true, f)?;
        }
        Ok(())
    }

    /// Select ladder rung 3's score budget across **all six** attentions this block runs: the video
    /// and audio self+text attentions and both cross-modal attentions. Bounding only the video half
    /// would leave the audio branch's scores unbounded while the contract claimed the rung.
    pub(crate) fn set_attention_budget(&mut self, budget: usize) {
        self.attn1.set_attention_budget(budget);
        self.attn2.set_attention_budget(budget);
        if let Some(audio) = &mut self.audio {
            for attn in [
                &mut audio.a_attn1,
                &mut audio.a_attn2,
                &mut audio.a2v,
                &mut audio.v2a,
            ] {
                attn.set_attention_budget(budget);
            }
        }
    }

    /// The budget this block's attentions carry. Read from the video self-attention; the six are
    /// written together by [`Self::set_attention_budget`].
    pub(crate) fn attention_budget(&self) -> usize {
        self.attn1.attn_budget
    }

    /// Self-attn (RoPE) → prompt-modulated text cross-attention (no RoPE), for one modality.
    #[allow(clippy::too_many_arguments)]
    fn self_and_text(
        &self,
        x: &Tensor,
        attn1: &Attention,
        attn2: &Attention,
        sst: &Tensor,
        pst: &Tensor,
        a: &AvStreamArgs,
        run_self: bool,
    ) -> Result<Tensor> {
        let x = if run_self {
            let msa = ada_values(sst, a.ts_emb, 0, 3)?;
            let norm = ltx_rms_adaln(x, self.eps, &msa[1], &msa[0])?;
            let attn = attn1.forward(&norm, None, Some((a.cos, a.sin)), None, a.scales)?;
            gated(x, &attn, &msa[2])?
        } else {
            x.clone()
        };

        let p = ada_values(pst, a.prompt_ts, 0, 2)?;
        let context = modulate(a.context, &p[1], &p[0])?;

        let ca = ada_values(sst, a.ts_emb, 6, 9)?;
        let norm_ca = ltx_rms_adaln(&x, self.eps, &ca[1], &ca[0])?;
        let cross = match &a.nag {
            // The negative context takes the same per-block prompt modulation as the positive.
            Some(nag) => {
                let negative = modulate(nag.context, &p[1], &p[0])?;
                attn2.forward_nag(&norm_ca, &context, nag, &negative, a.scales)?
            }
            None => attn2.forward(&norm_ca, Some(&context), None, None, a.scales)?,
        };
        gated(&x, &cross, &ca[2])
    }

    fn feed_forward(
        &self,
        x: &Tensor,
        ff: &FeedForward,
        sst: &Tensor,
        args: &AvStreamArgs<'_>,
    ) -> Result<Tensor> {
        let mlp = ada_values(sst, args.ts_emb, 3, 6)?;
        let norm = ltx_rms_adaln(x, self.eps, &mlp[1], &mlp[0])?;
        let ff_out = ff.forward(&norm, args.scales)?;
        gated(x, &ff_out, &mlp[2])
    }

    /// Joint forward with the attention-level controls consumed by the dev sampler.  This never
    /// skips a block: only the selected attention calls can be absent.
    fn forward_controlled(
        &self,
        vx: &Tensor,
        ax: &Tensor,
        v: &AvStreamArgs,
        a: &AvStreamArgs,
        control: AvAttentionPlan,
    ) -> Result<(Tensor, Tensor)> {
        let audio = self.require_audio()?;
        let mut vx = self.self_and_text(
            vx,
            &self.attn1,
            &self.attn2,
            &self.v_sst,
            &self.v_pst,
            v,
            control.run_self,
        )?;
        let mut ax = self.self_and_text(
            ax,
            &audio.a_attn1,
            &audio.a_attn2,
            &audio.a_sst,
            &audio.a_pst,
            a,
            control.run_self,
        )?;

        if control.run_cross_modal {
            // Cross-modal — both directions read the pre-update rms_norm snapshots: each modulation
            // re-normalizes the pre-update stream inside the fused AdaLN (deterministic, so every
            // use sees the same norm as the former single snapshot).
            let (vx_n3, ax_n3) = (vx.clone(), ax.clone());
            let (a_cross_ss, a_cross_gate, v_cross_ss, v_cross_gate) = match (
                a.cross_ss_ts,
                a.cross_gate_ts,
                v.cross_ss_ts,
                v.cross_gate_ts,
            ) {
                (Some(acs), Some(acg), Some(vcs), Some(vcg)) => (acs, acg, vcs, vcg),
                _ => {
                    return Err(candle_gen::candle_core::Error::Msg(
                        "ltx: cross-modal adaLN tensors missing on a video-only AvDiT".into(),
                    ));
                }
            };
            let (sca_a2v, sha_a2v, sca_v2a, sha_v2a, gate_v2a) = av_ca_ada(
                &audio.ca_audio_ss,
                &audio.ca_audio_gate,
                a_cross_ss,
                a_cross_gate,
            )?;
            let (scv_a2v, shv_a2v, scv_v2a, shv_v2a, gate_a2v) = av_ca_ada(
                &audio.ca_video_ss,
                &audio.ca_video_gate,
                v_cross_ss,
                v_cross_gate,
            )?;

            // Audio-to-Video: Q from video (video cross-PE), K/V from audio (audio cross-PE).
            let a2v = audio.a2v.forward(
                &ltx_rms_adaln(&vx_n3, self.eps, &scv_a2v, &shv_a2v)?,
                Some(&ltx_rms_adaln(&ax_n3, self.eps, &sca_a2v, &sha_a2v)?),
                Some((v.cross_cos, v.cross_sin)),
                Some((a.cross_cos, a.cross_sin)),
                v.scales,
            )?;
            vx = gated(&vx, &a2v, &gate_a2v)?;

            // Video-to-Audio: Q from audio (audio cross-PE), K/V from video (video cross-PE).
            let v2a = audio.v2a.forward(
                &ltx_rms_adaln(&ax_n3, self.eps, &sca_v2a, &sha_v2a)?,
                Some(&ltx_rms_adaln(&vx_n3, self.eps, &scv_v2a, &shv_v2a)?),
                Some((a.cross_cos, a.cross_sin)),
                Some((v.cross_cos, v.cross_sin)),
                a.scales,
            )?;
            ax = gated(&ax, &v2a, &gate_v2a)?;
        }

        vx = self.feed_forward(&vx, &self.ff, &self.v_sst, v)?;
        ax = self.feed_forward(&ax, &audio.a_ff, &audio.a_sst, a)?;
        Ok((vx, ax))
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorSpec {
    shape: Vec<usize>,
    dtype: DType,
    device: DeviceLocation,
}

impl TensorSpec {
    fn new(tensor: &Tensor) -> Self {
        Self {
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
            device: tensor.device().location(),
        }
    }

    fn matches(&self, tensor: &Tensor) -> bool {
        tensor.dims() == self.shape
            && tensor.dtype() == self.dtype
            && tensor.device().location() == self.device
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct TensorIdentity {
    id: TensorId,
    spec: TensorSpec,
}

impl TensorIdentity {
    fn new(tensor: &Tensor) -> Self {
        Self {
            id: tensor.id(),
            spec: TensorSpec::new(tensor),
        }
    }

    fn matches(&self, tensor: &Tensor) -> bool {
        tensor.id() == self.id && self.spec.matches(tensor)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct PreparedAvRequest {
    model_load_id: u64,
    video_latent: TensorSpec,
    audio_latent: TensorSpec,
    video_grid: TensorIdentity,
    audio_grid: TensorIdentity,
}

impl PreparedAvRequest {
    fn new(
        model_load_id: u64,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<Self> {
        let (_, video_tokens, _) = video_latent.dims3()?;
        let (_, audio_tokens, _) = audio_latent.dims3()?;
        let (_, _, video_grid_tokens, _) = video_grid.dims4()?;
        let (_, _, audio_grid_tokens, _) = audio_grid.dims4()?;
        if video_tokens != video_grid_tokens || audio_tokens != audio_grid_tokens {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ltx: latent token counts ({video_tokens}, {audio_tokens}) do not match position-grid token counts ({video_grid_tokens}, {audio_grid_tokens})"
            )));
        }
        Ok(Self {
            model_load_id,
            video_latent: TensorSpec::new(video_latent),
            audio_latent: TensorSpec::new(audio_latent),
            video_grid: TensorIdentity::new(video_grid),
            audio_grid: TensorIdentity::new(audio_grid),
        })
    }

    fn validate(
        &self,
        model_load_id: u64,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<()> {
        if model_load_id != self.model_load_id
            || !self.video_latent.matches(video_latent)
            || !self.audio_latent.matches(audio_latent)
            || !self.video_grid.matches(video_grid)
            || !self.audio_grid.matches(audio_grid)
        {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: prepared RoPE request identity does not match model, geometry, position grid, dtype, or device".into(),
            ));
        }
        Ok(())
    }
}

/// Request-scoped split-RoPE tables bound to the exact model load, position grids, latent geometry,
/// dtype, and device that created them. The denoise latent value may change while its spec stays fixed.
pub(crate) struct PreparedAvRope {
    request: PreparedAvRequest,
    v_cos: Tensor,
    v_sin: Tensor,
    vc_cos: Tensor,
    vc_sin: Tensor,
    a_cos: Tensor,
    a_sin: Tensor,
    ac_cos: Tensor,
    ac_sin: Tensor,
}

/// The LTX-2.3 **AudioVideo** DiT. Predicts `(video_velocity, audio_velocity)` from the two latent
/// token streams + shared text conditioning.
/// How the AvDiT's 48-block trunk is held — the intra-phase materialization axis
/// ([`LoadShape`](candle_gen::gen_core::LoadShape)), independent of phase-level component residency.
///
/// An enum rather than a boolean, and the forward branches on it rather than on a request flag.
/// That is deliberate: rung 4's failure mode is output-invisible, so the streamed path must be
/// **unrepresentable** alongside a resident stack rather than merely unselected. `Streamed` holds
/// zero blocks, which is the entire rung — a variant that kept the `Vec` "just in case" would bound
/// nothing while looking correct.
pub(crate) enum AvBlocks {
    /// The historical fast path: all `num_layers` blocks materialized and retained.
    Resident(Vec<AvBlock>),
    /// Rung 4: no blocks retained; each window rebuilds its own out of a fresh view.
    Streamed(crate::residency::LtxBlockStream),
}

impl AvBlocks {
    /// Blocks actually held resident. `0` for a streamed stack — the property rung 4 buys.
    pub(crate) fn resident_len(&self) -> usize {
        match self {
            Self::Resident(blocks) => blocks.len(),
            Self::Streamed(_) => 0,
        }
    }

    /// Blocks the stack RUNS, which a streamed stack still does in full.
    pub(crate) fn n_blocks(&self) -> usize {
        match self {
            Self::Resident(blocks) => blocks.len(),
            Self::Streamed(stream) => stream.n_blocks(),
        }
    }
}

struct TrainingRopeTable {
    positions: TensorIdentity,
    dim: usize,
    heads: usize,
    max_pos: Vec<i32>,
    cos: Tensor,
    sin: Tensor,
}

/// Retain only explicitly prepared immutable grids. Their canonical handles come from
/// TrainingPositionInterner, so equal bucket/reference contents share one allocation.
#[allow(clippy::too_many_arguments)]
fn prepare_rope_table(
    cache: &mut Vec<TrainingRopeTable>,
    positions: &Tensor,
    dim: usize,
    heads: usize,
    max_pos: Vec<i32>,
    theta: f64,
    device: &Device,
    budget: u64,
) -> Result<()> {
    if positions.track_op()
        || cache.iter().any(|entry| {
            entry.positions.matches(positions)
                && entry.dim == dim
                && entry.heads == heads
                && entry.max_pos == max_pos
        })
    {
        return Ok(());
    }
    // Older tables already reduce current free; charge just the new full pair.
    // Both outputs upload from host buffers: no extra device workspace or evicted
    // allocation can be credited before it has actually been released.
    candle_gen::train::flow_match::check_preparation_memory(
        "LTX training geometry",
        crate::rope::split_freqs_bytes(positions.dim(2)?, dim, heads),
        0,
        budget,
    )
    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
    let effective = if max_pos.len() == 1 && positions.dim(1)? != 1 {
        time_axis(positions)?
    } else {
        positions.clone()
    };
    let (cos, sin) = precompute_split_freqs_nd(&effective, dim, theta, &max_pos, heads, device)?;
    cache.push(TrainingRopeTable {
        positions: TensorIdentity::new(positions),
        dim,
        heads,
        max_pos,
        cos,
        sin,
    });
    Ok(())
}

#[cfg(test)]
mod prepared_rope_admission_tests {
    use super::*;

    #[test]
    fn equivalent_grids_reuse_tables_and_new_tables_require_incremental_headroom() -> Result<()> {
        let device = Device::Cpu;
        let mut interner = crate::rope::TrainingPositionInterner::default();
        let a = interner.intern(Tensor::from_vec(
            vec![0f32, 1., 1., 2.],
            (1, 1, 2, 2),
            &device,
        )?)?;
        let b = interner.intern(Tensor::from_vec(
            vec![0f32, 1., 1., 2.],
            (1, 1, 2, 2),
            &device,
        )?)?;
        let c = interner.intern(Tensor::from_vec(
            vec![0f32, 0.5, 0.5, 1.],
            (1, 1, 2, 2),
            &device,
        )?)?;
        let bytes = crate::rope::split_freqs_bytes(2, 8, 2);
        let mut cache = Vec::new();
        prepare_rope_table(&mut cache, &a, 8, 2, vec![20], 10_000., &device, bytes)?;
        let (cos, sin) = (cache[0].cos.id(), cache[0].sin.id());
        prepare_rope_table(&mut cache, &b, 8, 2, vec![20], 10_000., &device, 0)?;
        assert_eq!(cache.len(), 1);
        assert_eq!((cache[0].cos.id(), cache[0].sin.id()), (cos, sin));
        assert!(
            prepare_rope_table(&mut cache, &c, 8, 2, vec![20], 10_000., &device, bytes - 1)
                .is_err()
        );
        assert_eq!(cache.len(), 1);
        prepare_rope_table(&mut cache, &c, 8, 2, vec![20], 10_000., &device, bytes)?;
        assert_eq!(cache.len(), 2);
        let variable = candle_gen::candle_core::Var::from_tensor(&a)?;
        let live = interner.intern(variable.as_tensor().clone())?;
        assert!(live.track_op());
        prepare_rope_table(&mut cache, &live, 8, 2, vec![20], 10_000., &device, 0)?;
        assert_eq!(
            cache.len(),
            2,
            "live positions must not become frozen entries"
        );
        assert_ne!(cache[1].cos.id(), cos);
        assert_eq!(
            cache
                .iter()
                .map(|t| (t.cos.elem_count() + t.sin.elem_count()) as u64 * 4)
                .sum::<u64>(),
            2 * bytes
        );
        Ok(())
    }
}

/// Constant side tensors produced by [`AvDiT::forward_video_pre_main`] and reused by every block
/// segment during gradient-checkpointed video-only training.
#[derive(Clone)]
pub struct VideoMainCtx {
    ts_emb: Tensor,
    emb_ts: Tensor,
    prompt_ts: Tensor,
    context: Tensor,
    cos: Tensor,
    sin: Tensor,
}

pub struct AvDiT {
    video: AvStream,
    audio: Option<AvStream>,
    pub(crate) blocks: AvBlocks,
    pub(crate) ic_lora_effect: Option<crate::adapters::IcLoraEffect>,
    /// Rung 4's synchronized window schedule. Unused by a resident stack. The selected value is
    /// per-request and must be the one `forward` executes, or calibration evidence would describe a
    /// run that never happened.
    block_plan: std::sync::Mutex<BlockPlan>,
    /// Checked at every window boundary by the shared driver, which reports a cancelled render as
    /// `Error::Canceled` rather than a generic failure.
    cancel: CancelFlag,
    cfg: AvConfig,
    device: Device,
    load_id: u64,
    training_rope: Option<std::sync::Mutex<Vec<TrainingRopeTable>>>,
}

impl AvDiT {
    fn require_audio(&self) -> Result<&AvStream> {
        self.audio.as_ref().ok_or_else(|| {
            candle_gen::candle_core::Error::Msg(
                "ltx: audio/joint AV forward called on a video-only AvDiT".into(),
            )
        })
    }

    pub(crate) fn prepare_training(&mut self) -> Result<()> {
        let AvBlocks::Resident(blocks) = &mut self.blocks else {
            candle_gen::candle_core::bail!("LTX training requires resident blocks");
        };
        for block in blocks {
            block.attn1.prepare_training(true)?;
            block.attn2.prepare_training(false)?;
            if let Some(audio) = &mut block.audio {
                audio.a_attn1.prepare_training(true)?;
                for attention in [&mut audio.a_attn2, &mut audio.a2v, &mut audio.v2a] {
                    attention.prepare_training(false)?;
                }
            }
        }
        self.training_rope = Some(std::sync::Mutex::new(Vec::new()));
        Ok(())
    }

    pub(crate) fn prepare_training_positions(
        &self,
        video: Option<&Tensor>,
        audio: Option<&Tensor>,
    ) -> Result<()> {
        if !candle_gen::train::policy::cache_enabled() {
            return Ok(());
        }
        let mut specs = vec![(
            video,
            self.cfg.video.inner_dim(),
            self.cfg.video.num_heads,
            self.cfg.video.rope_max_pos.to_vec(),
        )];
        if self.audio.is_some() {
            specs.push((
                video,
                self.cfg.cross_inner,
                self.cfg.video.num_heads,
                vec![self.cfg.cross_max_pos],
            ));
            specs.push((
                audio,
                self.cfg.audio_inner(),
                self.cfg.audio_heads,
                vec![self.cfg.audio_max_pos],
            ));
            specs.push((
                audio,
                self.cfg.cross_inner,
                self.cfg.audio_heads,
                vec![self.cfg.cross_max_pos],
            ));
        }
        for (positions, dim, heads, max_pos) in specs {
            if let (Some(positions), Some(cache)) = (positions, &self.training_rope) {
                prepare_rope_table(
                    &mut candle_gen::lock_recover(cache),
                    positions,
                    dim,
                    heads,
                    max_pos,
                    self.cfg.video.rope_theta,
                    &self.device,
                    candle_gen::train::flow_match::device_training_budget_bytes(
                        &self.device,
                        "LTX training geometry",
                    ),
                )?;
            }
        }
        Ok(())
    }

    #[cfg(test)]
    pub(crate) fn training_rope_entries(&self) -> usize {
        self.training_rope
            .as_ref()
            .map_or(0, |cache| candle_gen::lock_recover(cache).len())
    }

    fn training_freqs(
        &self,
        positions: &Tensor,
        dim: usize,
        theta: f64,
        max_pos: &[i32],
        heads: usize,
        device: &Device,
    ) -> Result<(Tensor, Tensor)> {
        let cache = self.training_rope.as_ref().map(candle_gen::lock_recover);
        if let Some(cache) = &cache {
            if let Some(entry) = cache.iter().find(|entry| {
                !positions.track_op()
                    && entry.positions.matches(positions)
                    && entry.dim == dim
                    && entry.heads == heads
                    && entry.max_pos == max_pos
            }) {
                candle_gen::train::profile::cohort_reuse("ltx25:exact-grid-rope-storage-hit");
                return Ok((entry.cos.clone(), entry.sin.clone()));
            }
        }
        let effective = if max_pos.len() == 1 && positions.dim(1)? != 1 {
            time_axis(positions)?
        } else {
            positions.clone()
        };
        let (cos, sin) = precompute_split_freqs_nd(&effective, dim, theta, max_pos, heads, device)?;
        // Runtime misses (including periodic preview grids) are temporary. Only the
        // explicit dataset preparation above may extend the run-owned cache.
        Ok((cos, sin))
    }

    /// Build from a VarBuilder rooted at `model.diffusion_model.`.
    pub fn new(vb: VarBuilder, cfg: &AvConfig) -> Result<Self> {
        let (device, video, audio) = Self::streams(&vb, cfg)?;
        let mut blocks = Vec::with_capacity(cfg.video.num_layers);
        for i in 0..cfg.video.num_layers {
            blocks.push(AvBlock::load(
                vb.pp(format!("transformer_blocks.{i}")),
                cfg,
            )?);
        }
        let plan = BlockPlan::resident(blocks.len().max(1))
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        Ok(Self {
            video,
            audio: Some(audio),
            blocks: AvBlocks::Resident(blocks),
            block_plan: std::sync::Mutex::new(plan),
            cancel: CancelFlag::default(),
            cfg: cfg.clone(),
            device,
            ic_lora_effect: None,
            load_id: next_avdit_load_id(),
            training_rope: None,
        })
    }

    /// Build a video-only reduction from a VarBuilder rooted at `model.diffusion_model.`.
    ///
    /// Loads only the video stream (`patchify_proj`, `adaln_single`, `prompt_adaln_single`,
    /// `scale_shift_table`, `proj_out`, optional `keyframes_abs_pos_embedding`) and each block's
    /// video `attn1`, `attn2`, and `ff` leaves — omitting the audio stream and bidirectional
    /// cross-modal branches (~30% VRAM savings for video-only LTX-2.3 LoRA training and zero dead
    /// audio/cross-modal LoRA targets).
    pub fn new_video_only(vb: VarBuilder, cfg: &TransformerConfig) -> Result<Self> {
        let device = vb.device().clone();
        let video = AvStream::load(
            &vb,
            "patchify_proj",
            "adaln_single",
            "prompt_adaln_single",
            None,
            None,
            "scale_shift_table",
            "proj_out",
            cfg.inner_dim(),
            cfg.norm_eps,
            cfg.use_keyframes_abs_pos_embedding
                .then_some("keyframes_abs_pos_embedding"),
        )?;
        let mut blocks = Vec::with_capacity(cfg.num_layers);
        for i in 0..cfg.num_layers {
            blocks.push(AvBlock::load_video_only(
                vb.pp(format!("transformer_blocks.{i}")),
                cfg,
            )?);
        }
        let plan = BlockPlan::resident(blocks.len().max(1))
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        Ok(Self {
            video,
            audio: None,
            blocks: AvBlocks::Resident(blocks),
            block_plan: std::sync::Mutex::new(plan),
            cancel: CancelFlag::default(),
            cfg: AvConfig {
                video: cfg.clone(),
                ..AvConfig::ltx_2_3()
            },
            device,
            ic_lora_effect: None,
            load_id: next_avdit_load_id(),
            training_rope: None,
        })
    }

    /// Load the non-block surface shared by resident and streamed trunks.
    fn streams(vb: &VarBuilder, cfg: &AvConfig) -> Result<(Device, AvStream, AvStream)> {
        let device = vb.device().clone();
        let video = AvStream::load(
            vb,
            "patchify_proj",
            "adaln_single",
            "prompt_adaln_single",
            Some("av_ca_video_scale_shift_adaln_single"),
            Some("av_ca_a2v_gate_adaln_single"),
            "scale_shift_table",
            "proj_out",
            cfg.video.inner_dim(),
            cfg.video.norm_eps,
            cfg.video
                .use_keyframes_abs_pos_embedding
                .then_some("keyframes_abs_pos_embedding"),
        )?;
        let audio = AvStream::load(
            vb,
            "audio_patchify_proj",
            "audio_adaln_single",
            "audio_prompt_adaln_single",
            Some("av_ca_audio_scale_shift_adaln_single"),
            Some("av_ca_v2a_gate_adaln_single"),
            "audio_scale_shift_table",
            "audio_proj_out",
            cfg.audio_inner(),
            cfg.video.norm_eps,
            // The reference never builds a keyframe marker for the audio stream (`_init_video` only).
            None,
        )?;
        Ok((device, video, audio))
    }

    fn from_stream_surface(
        vb: VarBuilder,
        cfg: &AvConfig,
        stream: crate::residency::LtxBlockStream,
    ) -> Result<Self> {
        let (device, video, audio) = Self::streams(&vb, cfg)?;
        let plan = BlockPlan::new(stream.n_blocks(), 1)
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        Ok(Self {
            video,
            audio: Some(audio),
            blocks: AvBlocks::Streamed(stream),
            block_plan: std::sync::Mutex::new(plan),
            cancel: CancelFlag::default(),
            cfg: cfg.clone(),
            device,
            ic_lora_effect: None,
            load_id: next_avdit_load_id(),
            training_rope: None,
        })
    }

    /// Rung 4's load: build the resident stream surface from `vb`, hold **zero** blocks, and rebuild
    /// each one per window out of `stream` during the forward.
    ///
    /// `vb` is still read for the patchify/adaLN/output-head tensors, which are small, are used on
    /// every forward, and would cost a re-read per window for no residency saving. The 48-block
    /// trunk — the part rung 4 exists to bound — is the only thing deferred.
    pub fn new_block_streamed(
        vb: VarBuilder,
        cfg: &AvConfig,
        stream: crate::residency::LtxBlockStream,
    ) -> Result<Self> {
        if stream.n_blocks() != cfg.video.num_layers {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ltx: the block stream declares {} blocks but the config declares {} — a plan built \
                 from a desynchronized depth would silently skip or repeat layers",
                stream.n_blocks(),
                cfg.video.num_layers
            )));
        }
        Self::from_stream_surface(vb, cfg, stream)
    }

    /// Whether this AvDiT defers its block trunk. The loader-identity predicate: rung 4's failure is
    /// invisible in output, so a caller that needs to know *which* loader it got asks here rather
    /// than inferring it from a request flag it passed in.
    pub fn is_block_streamed(&self) -> bool {
        matches!(self.blocks, AvBlocks::Streamed(_))
    }

    /// Blocks held resident. `0` on a streamed stack — that is the entire rung.
    pub fn resident_blocks(&self) -> usize {
        self.blocks.resident_len()
    }

    /// Blocks the stack runs, streamed or not.
    pub fn num_blocks(&self) -> usize {
        self.blocks.n_blocks()
    }

    /// Declarative [`candle_gen::block_stack::BlockStackLayout`] for LTX given depth, window, and
    /// streamability.
    pub fn block_stack_layout_for(
        num_blocks: usize,
        window: usize,
        streamable: bool,
    ) -> candle_gen::block_stack::BlockStackLayout {
        use candle_gen::block_stack::{BlockGroupKind, BlockGroupLayout, BlockStackLayout};
        BlockStackLayout::single_group(
            "ltx_av",
            BlockGroupLayout::new(
                "transformer_blocks",
                "transformer_blocks.",
                BlockGroupKind::CrossAttention,
                num_blocks,
            )
            .with_streamable(streamable)
            .with_default_window_size(Some(window))
            .with_checkpoint(true)
            .with_perturbation(true),
        )
    }

    /// Declarative [`candle_gen::block_stack::BlockStackLayout`] describing LTX's Audio-Video DiT
    /// block stack (`SW-7007` / `COMP-3`).
    pub fn block_stack_layout(&self) -> candle_gen::block_stack::BlockStackLayout {
        let window = candle_gen::lock_recover(&self.block_plan).window();
        Self::block_stack_layout_for(self.blocks.n_blocks(), window, self.is_block_streamed())
    }

    /// Select rung 4's window size for the requests that follow.
    ///
    /// Rejected on a resident stack rather than ignored: silently accepting a window on a stack that
    /// cannot honour it is how a calibration record comes to describe a run that never happened.
    pub fn set_transformer_window(&self, window: usize) -> Result<()> {
        let AvBlocks::Streamed(stream) = &self.blocks else {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: a transformer window was selected on a resident block stack — rung 4 requires \
                 a deferred-materialization load"
                    .into(),
            ));
        };
        *candle_gen::lock_recover(&self.block_plan) = BlockPlan::new(stream.n_blocks(), window)
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        Ok(())
    }

    /// The window plan the next forward will execute.
    pub fn block_plan(&self) -> BlockPlan {
        *candle_gen::lock_recover(&self.block_plan)
    }

    /// Attach the request's cancel flag, checked at every window boundary.
    pub fn set_cancel(&mut self, cancel: CancelFlag) {
        self.cancel = cancel;
    }

    /// Select ladder rung 3's attention budget for the whole trunk.
    ///
    /// Both arms are load-bearing. On a resident stack the budget is written into the blocks that
    /// already exist; on a streamed stack there are no blocks yet, so it is recorded on the stream
    /// and replayed onto every block a window materializes. Setting only the first would leave the
    /// rung-3 + rung-4 composition — the one the cost-order default actually produces, since rung 4
    /// engages rung 3 — running unbounded attention with identical output.
    pub fn set_attention_budget(&mut self, budget: usize) {
        match &mut self.blocks {
            AvBlocks::Resident(blocks) => {
                for block in blocks {
                    block.set_attention_budget(budget);
                }
            }
            AvBlocks::Streamed(stream) => stream.set_attention_budget(budget),
        }
    }

    /// The budget the next forward will execute, read back from wherever it actually lives.
    pub fn attention_budget(&self) -> usize {
        match &self.blocks {
            AvBlocks::Resident(blocks) => blocks
                .first()
                .map(|block| block.attention_budget())
                .unwrap_or(candle_gen::ATTN_SCORES_BUDGET),
            AvBlocks::Streamed(stream) => stream.attention_budget(),
        }
    }

    /// Walk the complete LTX-2.3 AudioVideo inference adapter surface. This is a superset of the
    /// native video-attention training surface and is required by the official Eros distill LoRA.
    pub(crate) fn visit_adaptable_mut(
        &mut self,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        self.video.visit_adaptable_mut(f)?;
        if let Some(audio) = &mut self.audio {
            audio.visit_adaptable_mut(f)?;
        }
        // A streamed trunk holds no blocks to adapt. `LtxBlockStream::new` already refuses to
        // construct over a non-empty adapter set, so this is the second half of the same guarantee
        // rather than a silent drop: there is no block object here that an adapter could be
        // installed onto and then be rebuilt away by the next window.
        if let AvBlocks::Resident(blocks) = &mut self.blocks {
            for block in blocks {
                block.visit_adaptable_mut(f)?;
            }
        }
        Ok(())
    }

    pub(crate) fn device(&self) -> &Device {
        &self.device
    }

    /// Build the four split-RoPE tables once for a request. This deliberately has no model-owned cache:
    /// callers retain the prepared object for the render, avoiding host key extraction on each forward.
    pub(crate) fn prepare_rope(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<PreparedAvRope> {
        self.require_audio()?;
        let request = PreparedAvRequest::new(
            self.load_id,
            video_latent,
            audio_latent,
            video_grid,
            audio_grid,
        )?;
        let device = &self.device;
        let theta = self.cfg.video.rope_theta;
        // Self RoPE (video 3-axis @4096, audio 1-axis @2048) + cross RoPE (time axis @2048 both).
        let (v_cos, v_sin) = self.training_freqs(
            video_grid,
            self.cfg.video.inner_dim(),
            theta,
            &self.cfg.video.rope_max_pos,
            self.cfg.video.num_heads,
            device,
        )?;
        let (vc_cos, vc_sin) = self.training_freqs(
            video_grid,
            self.cfg.cross_inner,
            theta,
            &[self.cfg.cross_max_pos],
            self.cfg.video.num_heads,
            device,
        )?;
        let (a_cos, a_sin) = self.training_freqs(
            audio_grid,
            self.cfg.audio_inner(),
            theta,
            &[self.cfg.audio_max_pos],
            self.cfg.audio_heads,
            device,
        )?;
        let (ac_cos, ac_sin) = self.training_freqs(
            audio_grid,
            self.cfg.cross_inner,
            theta,
            &[self.cfg.cross_max_pos],
            self.cfg.audio_heads,
            device,
        )?;
        Ok(PreparedAvRope {
            request,
            v_cos: v_cos.clone(),
            v_sin: v_sin.clone(),
            vc_cos: vc_cos.clone(),
            vc_sin: vc_sin.clone(),
            a_cos: a_cos.clone(),
            a_sin: a_sin.clone(),
            ac_cos: ac_cos.clone(),
            ac_sin: ac_sin.clone(),
        })
    }

    /// Joint velocity forward.
    ///
    /// * `*_latent` — `[B, S, 128]` patchified tokens.
    /// * `sigma` — scalar σ (uniform T2V timestep, shared by both streams).
    /// * `*_context` — text embeddings (video 4096, audio 2048).
    /// * `*_grid` — position grids (video `[1,3,Tv,2]`, audio `[1,1,Ta,2]`).
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let prepared = self.prepare_rope(video_latent, audio_latent, video_grid, audio_grid)?;
        self.forward_prepared(
            video_latent,
            audio_latent,
            sigma,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            &prepared,
            &ScaleContext::new(),
            None,
        )
    }

    /// Joint training forward with independently masked per-token timesteps for both streams.
    /// Intrinsic, frozen, and appended-reference tokens pass timestep zero; generated target
    /// tokens receive the sampled sigma.  Keeping the two tables separate is required for
    /// video-conditioned-audio and audio-conditioned-video workflows.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_token_timed(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_timesteps: &Tensor,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let prepared = self.prepare_rope(video_latent, audio_latent, video_grid, audio_grid)?;
        self.forward_token_timed_prepared(
            video_latent,
            audio_latent,
            video_timesteps,
            audio_timesteps,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            &prepared,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_token_timed_prepared(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_timesteps: &Tensor,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        prepared: &PreparedAvRope,
    ) -> Result<(Tensor, Tensor)> {
        let scales = &ScaleContext::new();
        prepared.request.validate(
            self.load_id,
            video_latent,
            audio_latent,
            video_grid,
            audio_grid,
        )?;
        let b = video_latent.dim(0)?;
        for (name, timesteps, latent) in [
            ("video", video_timesteps, video_latent),
            ("audio", audio_timesteps, audio_latent),
        ] {
            if timesteps.dims2()? != (b, latent.dim(1)?) {
                return Err(candle_gen::candle_core::Error::Msg(format!(
                    "ltx: {name} timestep shape {:?} must be [batch={b}, tokens={}]",
                    timesteps.dims(),
                    latent.dim(1)?
                )));
            }
        }
        let audio = self.require_audio()?;
        let ts_mult = self.cfg.video.timestep_scale_multiplier;
        let v_ts = self
            .video
            .ts_embeds_tokens(video_timesteps, ts_mult, &self.device, scales)?;
        let a_ts = audio.ts_embeds_tokens(audio_timesteps, ts_mult, &self.device, scales)?;
        self.forward_with_ts(
            video_latent,
            audio_latent,
            video_context,
            audio_context,
            None,
            prepared,
            &v_ts,
            &a_ts,
            &AvPerturbation::none(),
            scales,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_prepared(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        prepared: &PreparedAvRope,
        scales: &ScaleContext<'_>,
        nag: Option<&LtxNagText>,
    ) -> Result<(Tensor, Tensor)> {
        let audio = self.require_audio()?;
        prepared.request.validate(
            self.load_id,
            video_latent,
            audio_latent,
            video_grid,
            audio_grid,
        )?;
        let device = &self.device;
        let b = video_latent.dim(0)?;
        let ts_mult = self.cfg.video.timestep_scale_multiplier;

        let v_ts = self.video.ts_embeds(sigma, ts_mult, b, device, scales)?;
        let a_ts = audio.ts_embeds(sigma, ts_mult, b, device, scales)?;
        // A uniform-sigma forward is unconditioned text-to-video: every video row is generated.
        let video_rows = [candle_gen::gen_core::nag::NagSpan::target(
            video_latent.dim(1)?,
        )];

        self.forward_with_ts(
            video_latent,
            audio_latent,
            video_context,
            audio_context,
            None,
            prepared,
            &v_ts,
            &a_ts,
            &AvPerturbation::none(),
            scales,
            nag.map(|text| LtxVideoNag {
                text,
                rows: &video_rows,
            }),
        )
    }

    /// Joint velocity forward with per-token video timesteps `[B, Sv]` and a uniform audio sigma.
    /// Used by every LTX image/keyframe/clip-conditioned lane.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_conditioned(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_conditioned_with_scales(
            video_latent,
            audio_latent,
            video_timesteps,
            audio_sigma,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            video_keyframes_mask,
            &ScaleContext::new(),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_conditioned_with_scales(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let prepared = self.prepare_rope(video_latent, audio_latent, video_grid, audio_grid)?;
        self.forward_conditioned_prepared(
            video_latent,
            audio_latent,
            video_timesteps,
            audio_sigma,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            video_keyframes_mask,
            &prepared,
            scales,
            nag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_conditioned_prepared(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        prepared: &PreparedAvRope,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_conditioned_prepared_controlled(
            video_latent,
            audio_latent,
            video_timesteps,
            audio_sigma,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            video_keyframes_mask,
            prepared,
            &AvPerturbation::none(),
            scales,
            nag,
        )
    }

    /// Controlled conditioned velocity forward for the LTX-2.5 dev sampler.  The prepared RoPE
    /// identity check remains in force for every one of the four branch evaluations.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_conditioned_prepared_controlled(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_sigma: f64,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        prepared: &PreparedAvRope,
        perturbation: &AvPerturbation,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        self.forward_conditioned_prepared_timed(
            video_latent,
            audio_latent,
            video_timesteps,
            audio_sigma,
            None,
            video_context,
            audio_context,
            video_grid,
            audio_grid,
            video_keyframes_mask,
            prepared,
            perturbation,
            scales,
            nag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_conditioned_prepared_timed(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_timesteps: &Tensor,
        audio_sigma: f64,
        audio_timesteps: Option<&Tensor>,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_grid: &Tensor,
        audio_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        prepared: &PreparedAvRope,
        perturbation: &AvPerturbation,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        prepared.request.validate(
            self.load_id,
            video_latent,
            audio_latent,
            video_grid,
            audio_grid,
        )?;
        let b = video_latent.dim(0)?;
        if video_timesteps.dims2()? != (b, video_latent.dim(1)?) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ltx: video timestep shape {:?} must be [batch={}, tokens={}]",
                video_timesteps.dims(),
                b,
                video_latent.dim(1)?
            )));
        }
        let audio = self.require_audio()?;
        let ts_mult = self.cfg.video.timestep_scale_multiplier;
        let v_ts = self
            .video
            .ts_embeds_tokens(video_timesteps, ts_mult, &self.device, scales)?;
        let a_ts = match audio_timesteps {
            Some(timesteps) => {
                if timesteps.dims2()? != (b, audio_latent.dim(1)?) {
                    candle_gen::candle_core::bail!(
                        "ltx: audio timestep shape must match the audio tokens"
                    );
                }
                audio.ts_embeds_tokens(timesteps, ts_mult, &self.device, scales)?
            }
            None => audio.ts_embeds(audio_sigma, ts_mult, b, &self.device, scales)?,
        };
        self.forward_with_ts(
            video_latent,
            audio_latent,
            video_context,
            audio_context,
            video_keyframes_mask,
            prepared,
            &v_ts,
            &a_ts,
            perturbation,
            scales,
            nag,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn forward_with_ts(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        prepared: &PreparedAvRope,
        v_ts: &AvTs,
        a_ts: &AvTs,
        perturbation: &AvPerturbation,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<(Tensor, Tensor)> {
        let (v_vel, a_vel, _) = self.forward_with_ts_and_hooks(
            video_latent,
            audio_latent,
            video_context,
            audio_context,
            video_keyframes_mask,
            prepared,
            v_ts,
            a_ts,
            perturbation,
            scales,
            nag,
            None,
            &mut candle_gen::block_stack::NoopBlockHooks,
        )?;
        #[cfg(feature = "model-inference-proof")]
        {
            __model_proof_device!(&v_vel);
            __model_proof_device!(&a_vel);
        }
        Ok((v_vel, a_vel))
    }

    /// Hook-accepting AV forward through [`candle_gen::block_stack::CandleBlockStack`] so callers
    /// can attach observation, perturbation-override, checkpoint, extra-KV, and window-lifecycle
    /// hooks to both resident and streamed LTX trunks.
    #[allow(clippy::too_many_arguments)]
    fn forward_with_ts_and_hooks<H>(
        &self,
        video_latent: &Tensor,
        audio_latent: &Tensor,
        video_context: &Tensor,
        audio_context: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        prepared: &PreparedAvRope,
        v_ts: &AvTs,
        a_ts: &AvTs,
        perturbation: &AvPerturbation,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
        stack_config: Option<candle_gen::block_stack::BlockStackConfig>,
        hooks: &mut H,
    ) -> Result<(
        Tensor,
        Tensor,
        candle_gen::block_stack::BlockStackDiagnostics,
    )>
    where
        H: candle_gen::block_stack::BlockStackHooks<(Tensor, Tensor)>,
    {
        let audio = self.require_audio()?;
        candle_gen::execution::runtime(&self.device, self.video.dtype);
        candle_gen::execution::runtime(&self.device, audio.dtype);
        let mut vx = self
            .video
            .patchify
            .forward_with_scales(&video_latent.to_dtype(self.video.dtype)?, scales)?;
        // sc-18758/sc-18789: the DFR keyframe-slot marker (video stream only). The DFR token loops
        // thread a real `(B, S, 1)` mask marking generated-keyframe slot tokens; every other path
        // passes `None`, keeping this an exact no-op.
        vx = apply_keyframes_embedding(
            &vx,
            self.video.keyframes_embedding.as_ref(),
            video_keyframes_mask,
        )?;
        let ax = audio
            .patchify
            .forward_with_scales(&audio_latent.to_dtype(audio.dtype)?, scales)?;
        let v_ctx = video_context.to_dtype(self.video.dtype)?;
        let a_ctx = audio_context.to_dtype(audio.dtype)?;
        let video_nag = prepare_video_nag(nag, &v_ctx, vx.dim(1)?)?;

        let va = AvStreamArgs {
            scales,
            ts_emb: &v_ts.ts_emb,
            prompt_ts: &v_ts.prompt_ts,
            context: &v_ctx,
            cos: &prepared.v_cos,
            sin: &prepared.v_sin,
            cross_cos: &prepared.vc_cos,
            cross_sin: &prepared.vc_sin,
            cross_ss_ts: v_ts.cross_ss_ts.as_ref(),
            cross_gate_ts: v_ts.cross_gate_ts.as_ref(),
            nag: nag
                .zip(video_nag.as_ref())
                .map(|(nag, (context, layout))| VideoTextNag {
                    context,
                    layout,
                    config: &nag.text.config,
                }),
        };
        let aa = AvStreamArgs {
            scales,
            ts_emb: &a_ts.ts_emb,
            prompt_ts: &a_ts.prompt_ts,
            context: &a_ctx,
            cos: &prepared.a_cos,
            sin: &prepared.a_sin,
            cross_cos: &prepared.ac_cos,
            cross_sin: &prepared.ac_sin,
            cross_ss_ts: a_ts.cross_ss_ts.as_ref(),
            cross_gate_ts: a_ts.cross_gate_ts.as_ref(),
            nag: None,
        };

        let stack = candle_gen::block_stack::CandleBlockStack::new(self.block_stack_layout())
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        let (branch, policy) = perturbation.to_block_stack_policy();
        let mut step_hooks = candle_gen::step_cache::StepCachePairBothBlockHooks::new(hooks);
        let ((vx, ax), diag) = match &self.blocks {
            AvBlocks::Resident(blocks) => {
                let cfg = stack_config.unwrap_or_else(|| {
                    candle_gen::block_stack::BlockStackConfig::resident_default()
                        .with_branch(branch)
                        .with_perturbation(policy)
                });
                stack
                    .run_resident(
                        0,
                        blocks,
                        &cfg,
                        &self.cancel,
                        (vx, ax),
                        &mut step_hooks,
                        |block, (vx, ax), _kv, ctx| {
                            let attn_plan = AvAttentionPlan {
                                run_self: ctx.perturbation.run_self_attention(),
                                run_cross_modal: ctx.perturbation.run_cross_modal_attention(),
                            };
                            Ok(block.forward_controlled(&vx, &ax, &va, &aa, attn_plan)?)
                        },
                    )
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?
            }
            AvBlocks::Streamed(stream) => {
                // Rung 4 via the shared CandleBlockStack driver (`SW-7007` / `COMP-3`).
                let plan = *candle_gen::lock_recover(&self.block_plan);
                let cfg = stack_config
                    .unwrap_or_else(|| {
                        candle_gen::block_stack::BlockStackConfig::windowed(plan.window())
                            .with_branch(branch)
                            .with_perturbation(policy)
                    })
                    .with_window(Some(plan.window()))
                    .with_cancel_per_block(false);
                candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &cfg,
                    &self.cancel,
                    (vx, ax),
                    &mut step_hooks,
                    || stream.open(),
                    |view: &mut VarBuilder<'static>, index| stream.materialize(view, index),
                    |block, (vx, ax), _kv, ctx| {
                        let attn_plan = AvAttentionPlan {
                            run_self: ctx.perturbation.run_self_attention(),
                            run_cross_modal: ctx.perturbation.run_cross_modal_attention(),
                        };
                        Ok(block.forward_controlled(&vx, &ax, &va, &aa, attn_plan)?)
                    },
                )
                .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?
            }
        };
        let v_vel = self.video.output_head(&vx, &v_ts.emb_ts, scales)?;
        let a_vel = audio.output_head(&ax, &a_ts.emb_ts, scales)?;
        Ok((v_vel, a_vel, diag))
    }

    /// Patchify, timestep/prompt modulation, context cast and split-RoPE table construction for
    /// the video-only reduction.
    pub fn forward_video_pre_main(
        &self,
        video_latent: &Tensor,
        sigma: f64,
        video_context: &Tensor,
        video_grid: &Tensor,
    ) -> Result<(Tensor, VideoMainCtx)> {
        let scales = &ScaleContext::new();
        let b = video_latent.dim(0)?;
        let v_ts = self.video.ts_embeds(
            sigma,
            self.cfg.video.timestep_scale_multiplier,
            b,
            &self.device,
            scales,
        )?;
        let (v_cos, v_sin) = self.training_freqs(
            video_grid,
            self.cfg.video.inner_dim(),
            self.cfg.video.rope_theta,
            &self.cfg.video.rope_max_pos,
            self.cfg.video.num_heads,
            &self.device,
        )?;
        let mut vx = self
            .video
            .patchify
            .forward_with_scales(&video_latent.to_dtype(self.video.dtype)?, scales)?;
        vx = apply_keyframes_embedding(&vx, self.video.keyframes_embedding.as_ref(), None)?;
        let v_ctx = video_context.to_dtype(self.video.dtype)?;
        Ok((
            vx,
            VideoMainCtx {
                ts_emb: v_ts.ts_emb,
                emb_ts: v_ts.emb_ts,
                prompt_ts: v_ts.prompt_ts,
                context: v_ctx,
                cos: v_cos,
                sin: v_sin,
            },
        ))
    }

    fn forward_video_block(block: &AvBlock, hidden: &Tensor, ctx: &VideoMainCtx) -> Result<Tensor> {
        let scales = &ScaleContext::new();
        // The video-only path never consumes the cross-modal fields. Reuse the self-RoPE tensors
        // to keep this borrowed argument bundle allocation-free.
        let va = AvStreamArgs {
            scales,
            ts_emb: &ctx.ts_emb,
            prompt_ts: &ctx.prompt_ts,
            context: &ctx.context,
            cos: &ctx.cos,
            sin: &ctx.sin,
            cross_cos: &ctx.cos,
            cross_sin: &ctx.sin,
            cross_ss_ts: None,
            cross_gate_ts: None,
            nag: None,
        };
        let hidden = block.self_and_text(
            hidden,
            &block.attn1,
            &block.attn2,
            &block.v_sst,
            &block.v_pst,
            &va,
            true,
        )?;
        block.feed_forward(&hidden, &block.ff, &block.v_sst, &va)
    }

    /// One checkpoint segment per transformer block (`[hidden] -> [hidden]`) for video-only
    /// gradient-checkpointed training.
    pub fn video_main_block_segments<'a>(
        &'a self,
        ctx: &'a VideoMainCtx,
    ) -> Result<Vec<Segment<'a>>> {
        let AvBlocks::Resident(blocks) = &self.blocks else {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: the video-only training segments require a resident block stack".into(),
            ));
        };
        Ok(blocks
            .iter()
            .map(|block| -> Segment<'a> {
                Box::new(move |state: &[Tensor]| {
                    Ok(vec![Self::forward_video_block(block, &state[0], ctx)?])
                })
            })
            .collect())
    }

    /// Borrow the resident/host block slice for shared trainer block-swap planning (`SW-7433`).
    pub(crate) fn train_blocks(&self) -> Result<&[AvBlock]> {
        match &self.blocks {
            AvBlocks::Resident(blocks) => Ok(blocks),
            AvBlocks::Streamed(_) => Err(candle_gen::candle_core::Error::Msg(
                "ltx: trainer block swap expects materialized/host-swappable blocks".into(),
            )),
        }
    }

    /// Mutable access to the block slice for host offload / device restore (`SW-7433`).
    pub(crate) fn train_blocks_mut(&mut self) -> Result<&mut [AvBlock]> {
        match &mut self.blocks {
            AvBlocks::Resident(blocks) => Ok(blocks),
            AvBlocks::Streamed(_) => Err(candle_gen::candle_core::Error::Msg(
                "ltx: trainer block swap expects materialized/host-swappable blocks".into(),
            )),
        }
    }

    /// Approximate frozen trunk weight bytes (embedders, output heads, tables) that stay
    /// device-resident when blocks stream 1 at a time (`SW-7433`).
    pub fn trunk_weight_bytes(&self) -> u64 {
        let stream_bytes = |s: &AvStream| {
            s.patchify
                .base_weight_bytes()
                .saturating_add(tensor_bytes(&s.scale_shift_table))
                .saturating_add(s.proj_out.base_weight_bytes())
                .saturating_add(opt_tensor_bytes(s.keyframes_embedding.as_ref()))
        };
        stream_bytes(&self.video).saturating_add(self.audio.as_ref().map_or(0, stream_bytes))
    }

    /// Per-block video checkpoint segments driven through [`HostBlockWindow`] so frozen blocks
    /// stage 1 at a time onto device during forward and reverse-order backward (`SW-7433`).
    pub(crate) fn video_main_block_segments_windowed<'a>(
        window: &'a HostBlockWindow<'a, AvBlock>,
        ctx: &'a VideoMainCtx,
    ) -> Vec<Segment<'a>> {
        (0..window.len())
            .map(|layer| -> Segment<'a> {
                Box::new(move |state: &[Tensor]| {
                    let blk = window
                        .stage_block(layer)
                        .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
                    Ok(vec![Self::forward_video_block(&blk, &state[0], ctx)?])
                })
            })
            .collect()
    }

    /// Video-only inference forward staging host-offloaded blocks 1 at a time (used for preview
    /// renders during streamed training without promoting all blocks back to device, `SW-7433`).
    pub(crate) fn forward_video_only_windowed(
        &self,
        video_latent: &Tensor,
        sigma: f64,
        video_context: &Tensor,
        video_grid: &Tensor,
        window: &HostBlockWindow<'_, AvBlock>,
    ) -> Result<Tensor> {
        let (mut vx, ctx) =
            self.forward_video_pre_main(video_latent, sigma, video_context, video_grid)?;
        for layer in 0..window.len() {
            let blk = window
                .stage_block(layer)
                .map_err(|e| candle_gen::candle_core::Error::Msg(e.to_string()))?;
            vx = Self::forward_video_block(&blk, &vx, &ctx)?;
        }
        self.video_velocity_out(&vx, &ctx)
    }

    /// Final affine-free LayerNorm, two-row adaLN modulation and video velocity projection.
    pub fn video_velocity_out(&self, hidden: &Tensor, ctx: &VideoMainCtx) -> Result<Tensor> {
        self.video
            .output_head(hidden, &ctx.emb_ts, &ScaleContext::new())
    }

    /// The inference `AvDiT`'s video-only reduction used by LoRA training: video patch/timestep
    /// preparation, then each block's video self-attention, text cross-attention and feed-forward
    /// branches, followed by the video velocity head. Audio and bidirectional cross-modal branches
    /// are deliberately absent, matching the reference trainer's `audio=None` path.
    pub fn forward_video_only(
        &self,
        video_latent: &Tensor,
        sigma: f64,
        video_context: &Tensor,
        video_grid: &Tensor,
    ) -> Result<Tensor> {
        let AvBlocks::Resident(blocks) = &self.blocks else {
            // The video-only reduction is the LoRA TRAINING path, which never streams: an adapted
            // load cannot construct a stream at all. Refusing by name beats silently running a
            // zero-block trunk and returning a plausible velocity.
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: the video-only training forward requires a resident block stack".into(),
            ));
        };
        let (mut vx, ctx) =
            self.forward_video_pre_main(video_latent, sigma, video_context, video_grid)?;
        for block in blocks {
            vx = Self::forward_video_block(block, &vx, &ctx)?;
        }
        self.video_velocity_out(&vx, &ctx)
    }

    /// Video-only training forward with a per-token timestep table.  This is the single-active
    /// LTX-2.5 workflow path; unlike the scalar legacy helper it keeps intrinsic and frozen
    /// target tokens at sigma zero.
    pub(crate) fn forward_video_only_token_timed(
        &self,
        video_latent: &Tensor,
        video_timesteps: &Tensor,
        video_context: &Tensor,
        video_grid: &Tensor,
    ) -> Result<Tensor> {
        self.forward_video_only_conditioned(
            video_latent,
            video_timesteps,
            video_context,
            video_grid,
            None,
        )
    }

    /// Audio-only AV-DiT reduction for the upstream audio-only LoRA workflows.  This is not a
    /// fabricated zero-video joint call: the absent video stream is never patchified, noised, or
    /// forwarded, while audio self/text/FF branches remain identical to the joint architecture.
    pub fn forward_audio_only(
        &self,
        audio_latent: &Tensor,
        sigma: f64,
        audio_context: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<Tensor> {
        let audio = self.require_audio()?;
        let scales = &ScaleContext::new();
        let b = audio_latent.dim(0)?;
        let a_ts = audio.ts_embeds(
            sigma,
            self.cfg.video.timestep_scale_multiplier,
            b,
            &self.device,
            scales,
        )?;
        let (a_cos, a_sin) = self.training_freqs(
            audio_grid,
            self.cfg.audio_inner(),
            self.cfg.video.rope_theta,
            &[self.cfg.audio_max_pos],
            self.cfg.audio_heads,
            &self.device,
        )?;
        let mut ax = audio
            .patchify
            .forward_with_scales(&audio_latent.to_dtype(audio.dtype)?, scales)?;
        let a_ctx = audio_context.to_dtype(audio.dtype)?;
        let aa = AvStreamArgs {
            scales,
            ts_emb: &a_ts.ts_emb,
            prompt_ts: &a_ts.prompt_ts,
            context: &a_ctx,
            cos: &a_cos,
            sin: &a_sin,
            cross_cos: &a_cos,
            cross_sin: &a_sin,
            cross_ss_ts: a_ts.cross_ss_ts.as_ref(),
            cross_gate_ts: a_ts.cross_gate_ts.as_ref(),
            nag: None,
        };
        let AvBlocks::Resident(blocks) = &self.blocks else {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: the audio-only training forward requires a resident block stack".into(),
            ));
        };
        for block in blocks {
            let ab = block.require_audio()?;
            ax = block.self_and_text(
                &ax,
                &ab.a_attn1,
                &ab.a_attn2,
                &ab.a_sst,
                &ab.a_pst,
                &aa,
                true,
            )?;
            ax = block.feed_forward(&ax, &ab.a_ff, &ab.a_sst, &aa)?;
        }
        audio.output_head(&ax, &a_ts.emb_ts, scales)
    }

    /// Audio-only training forward with a per-token timestep table.  Audio-only and
    /// audio-conditioned workflows must not collapse their clean/frozen token mask to a scalar
    /// sigma merely because the video stream is absent.
    pub(crate) fn forward_audio_only_token_timed(
        &self,
        audio_latent: &Tensor,
        audio_timesteps: &Tensor,
        audio_context: &Tensor,
        audio_grid: &Tensor,
    ) -> Result<Tensor> {
        let audio = self.require_audio()?;
        let scales = &ScaleContext::new();
        let b = audio_latent.dim(0)?;
        if audio_timesteps.dims2()? != (b, audio_latent.dim(1)?) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ltx: audio timestep shape {:?} must be [batch={b}, tokens={}]",
                audio_timesteps.dims(),
                audio_latent.dim(1)?
            )));
        }
        let a_ts = audio.ts_embeds_tokens(
            audio_timesteps,
            self.cfg.video.timestep_scale_multiplier,
            &self.device,
            scales,
        )?;
        let (a_cos, a_sin) = self.training_freqs(
            audio_grid,
            self.cfg.audio_inner(),
            self.cfg.video.rope_theta,
            &[self.cfg.audio_max_pos],
            self.cfg.audio_heads,
            &self.device,
        )?;
        let mut ax = audio
            .patchify
            .forward_with_scales(&audio_latent.to_dtype(audio.dtype)?, scales)?;
        let a_ctx = audio_context.to_dtype(audio.dtype)?;
        let aa = AvStreamArgs {
            scales,
            ts_emb: &a_ts.ts_emb,
            prompt_ts: &a_ts.prompt_ts,
            context: &a_ctx,
            cos: &a_cos,
            sin: &a_sin,
            cross_cos: &a_cos,
            cross_sin: &a_sin,
            cross_ss_ts: a_ts.cross_ss_ts.as_ref(),
            cross_gate_ts: a_ts.cross_gate_ts.as_ref(),
            nag: None,
        };
        let AvBlocks::Resident(blocks) = &self.blocks else {
            return Err(candle_gen::candle_core::Error::Msg(
                "ltx: the audio-only training forward requires a resident block stack".into(),
            ));
        };
        for block in blocks {
            let ab = block.require_audio()?;
            ax = block.self_and_text(
                &ax,
                &ab.a_attn1,
                &ab.a_attn2,
                &ab.a_sst,
                &ab.a_pst,
                &aa,
                true,
            )?;
            ax = block.feed_forward(&ax, &ab.a_ff, &ab.a_sst, &aa)?;
        }
        audio.output_head(&ax, &a_ts.emb_ts, scales)
    }

    /// **Video-only** forward with per-token video timesteps and the DFR keyframes mask — the
    /// reference `LTXModel` called with `audio=None` on a conditioned token state (the DFR
    /// temporal-round tile denoise): the audio stream is skipped and the cross-modal attentions do
    /// not run; each block is video self-attention + text cross-attention + feed-forward
    /// (sc-18789; the uniform-sigma sibling above serves LoRA training).
    pub fn forward_video_only_conditioned(
        &self,
        video_latent: &Tensor,
        video_timesteps: &Tensor,
        video_context: &Tensor,
        video_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
    ) -> Result<Tensor> {
        self.forward_video_only_conditioned_controlled(
            video_latent,
            video_timesteps,
            video_context,
            video_grid,
            video_keyframes_mask,
            &AvPerturbation::none(),
            &ScaleContext::new(),
            None,
        )
    }

    /// Controlled single-video-stream forward for the Dev validation route.  This retains the
    /// ordinary video-only topology while letting STG suppress self-attention at the selected
    /// block indices; text cross-attention and FF remain active at every block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_video_only_conditioned_controlled(
        &self,
        video_latent: &Tensor,
        video_timesteps: &Tensor,
        video_context: &Tensor,
        video_grid: &Tensor,
        video_keyframes_mask: Option<&Tensor>,
        perturbation: &AvPerturbation,
        scales: &ScaleContext<'_>,
        nag: Option<LtxVideoNag<'_>>,
    ) -> Result<Tensor> {
        let b = video_latent.dim(0)?;
        if video_timesteps.dims2()? != (b, video_latent.dim(1)?) {
            return Err(candle_gen::candle_core::Error::Msg(format!(
                "ltx: video timestep shape {:?} must be [batch={}, tokens={}]",
                video_timesteps.dims(),
                b,
                video_latent.dim(1)?
            )));
        }
        let v_ts = self.video.ts_embeds_tokens(
            video_timesteps,
            self.cfg.video.timestep_scale_multiplier,
            &self.device,
            scales,
        )?;
        let (v_cos, v_sin) = self.training_freqs(
            video_grid,
            self.cfg.video.inner_dim(),
            self.cfg.video.rope_theta,
            &self.cfg.video.rope_max_pos,
            self.cfg.video.num_heads,
            &self.device,
        )?;
        let mut vx = self
            .video
            .patchify
            .forward_with_scales(&video_latent.to_dtype(self.video.dtype)?, scales)?;
        vx = apply_keyframes_embedding(
            &vx,
            self.video.keyframes_embedding.as_ref(),
            video_keyframes_mask,
        )?;
        let v_ctx = video_context.to_dtype(self.video.dtype)?;
        let video_nag = prepare_video_nag(nag, &v_ctx, vx.dim(1)?)?;
        // The video-only path never consumes the cross-modal fields; reuse the self-RoPE tensors.
        let va = AvStreamArgs {
            scales,
            ts_emb: &v_ts.ts_emb,
            prompt_ts: &v_ts.prompt_ts,
            context: &v_ctx,
            cos: &v_cos,
            sin: &v_sin,
            cross_cos: &v_cos,
            cross_sin: &v_sin,
            cross_ss_ts: None,
            cross_gate_ts: None,
            nag: nag
                .zip(video_nag.as_ref())
                .map(|(nag, (context, layout))| VideoTextNag {
                    context,
                    layout,
                    config: &nag.text.config,
                }),
        };
        let stack = candle_gen::block_stack::CandleBlockStack::new(self.block_stack_layout())
            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
        let (branch, policy) = perturbation.to_block_stack_policy();
        vx = match &self.blocks {
            AvBlocks::Resident(blocks) => {
                let cfg = candle_gen::block_stack::BlockStackConfig::resident_default()
                    .with_branch(branch)
                    .with_perturbation(policy);
                let mut hooks = candle_gen::step_cache::StepCacheSingleBlockHooks::new(
                    candle_gen::block_stack::NoopBlockHooks,
                );
                let (out, _) = stack
                    .run_resident(
                        0,
                        blocks,
                        &cfg,
                        &self.cancel,
                        vx,
                        &mut hooks,
                        |block, vx, _kv, ctx| {
                            let vx = block.self_and_text(
                                &vx,
                                &block.attn1,
                                &block.attn2,
                                &block.v_sst,
                                &block.v_pst,
                                &va,
                                ctx.perturbation.run_self_attention(),
                            )?;
                            Ok(block.feed_forward(&vx, &block.ff, &block.v_sst, &va)?)
                        },
                    )
                    .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                out
            }
            AvBlocks::Streamed(stream) => {
                let plan = *candle_gen::lock_recover(&self.block_plan);
                let cfg = candle_gen::block_stack::BlockStackConfig::windowed(plan.window())
                    .with_branch(branch)
                    .with_perturbation(policy)
                    .with_cancel_per_block(false);
                let mut hooks = candle_gen::step_cache::StepCacheSingleBlockHooks::new(
                    candle_gen::block_stack::NoopBlockHooks,
                );
                let (out, _) = candle_gen::block_stack::run_streamed(
                    &stack,
                    &self.device,
                    0,
                    &cfg,
                    &self.cancel,
                    vx,
                    &mut hooks,
                    || stream.open(),
                    |view: &mut VarBuilder<'static>, index| stream.materialize(view, index),
                    |block, vx, _kv, ctx| {
                        let vx = block.self_and_text(
                            &vx,
                            &block.attn1,
                            &block.attn2,
                            &block.v_sst,
                            &block.v_pst,
                            &va,
                            ctx.perturbation.run_self_attention(),
                        )?;
                        Ok(block.feed_forward(&vx, &block.ff, &block.v_sst, &va)?)
                    },
                )
                .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))?;
                out
            }
        };
        self.video.output_head(&vx, &v_ts.emb_ts, scales)
    }
}

impl LoraHost for AvDiT {
    /// The trainer owns the same resident AV trunk inference uses.  This is deliberately full
    /// modality enumeration: each block contributes video/audio self and text attention, both
    /// cross-modal directions, and the optional config-shaped FF paths.
    fn visit_lora_mut(
        &mut self,
        f: &mut dyn FnMut(&mut LoraLinear) -> candle_gen::Result<()>,
    ) -> candle_gen::Result<()> {
        match &mut self.blocks {
            AvBlocks::Resident(blocks) => {
                for block in blocks {
                    block.visit_lora_mut(&mut |linear| {
                        f(linear)
                            .map_err(|error| candle_gen::candle_core::Error::Msg(error.to_string()))
                    })?;
                }
                Ok(())
            }
            AvBlocks::Streamed(_) => Err(candle_gen::CandleError::Msg(
                "ltx training refuses a streamed transformer: trainable adapters must remain attached to the resident AV blocks".into(),
            )),
        }
    }
}

/// SW-6129: the LTX DiT AdaLN sites (block self / text-cross / cross-modal / FFN modulations and
/// the output head) are the shared fused AdaLN over their exact former chains.
#[cfg(test)]
mod ltx_adaln_route_tests {
    use super::*;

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

    /// `x` `[2, 33, inner]` in `dt` and per-token `[2, 33, inner]` modulation from `ada_values` (a
    /// 9-row table plus the token-wise timestep embedding), as the blocks build it.
    fn operands(inner: usize, dt: DType, dev: &Device) -> (Tensor, Vec<Tensor>) {
        let x = values(&[2, 33, inner], 1, 3.0, 0.3, dev)
            .to_dtype(dt)
            .unwrap();
        let table = values(&[9, inner], 2, 0.3, 0.0, dev).to_dtype(dt).unwrap();
        let ts = values(&[2, 33, 9 * inner], 3, 0.3, 0.0, dev)
            .to_dtype(dt)
            .unwrap();
        (x, ada_values(&table, &ts, 0, 3).unwrap())
    }

    /// CPU: both fused sites are bit-identical to `modulate(rms_noweight(x))` /
    /// `modulate(layer_norm_noaffine(x))` at the video (4096) and audio (2048) widths.
    #[test]
    fn ltx_adaln_matches_the_former_chains() {
        for inner in [2048usize, 4096] {
            for dt in [DType::BF16, DType::F32, DType::F16] {
                let (x, m) = operands(inner, dt, &Device::Cpu);
                let rms_former = modulate(&rms_noweight(&x, 1e-6).unwrap(), &m[1], &m[0]).unwrap();
                let rms = ltx_rms_adaln(&x, 1e-6, &m[1], &m[0]).unwrap();
                assert_eq!(bits(&rms), bits(&rms_former), "rms {inner} {dt:?}");
                let head_former =
                    modulate(&layer_norm_noaffine(&x, 1e-6).unwrap(), &m[1], &m[0]).unwrap();
                let head = ltx_head_adaln(&x, 1e-6, &m[1], &m[0]).unwrap();
                assert_eq!(bits(&head), bits(&head_former), "head {inner} {dt:?}");
            }
        }
    }

    /// CUDA bf16: the RMS and head AdaLN forms take the fused kernel, bit-identical to the
    /// switch-off reference.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_adaln_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::modulate::ADALN_PATH;
        const CALLS: u64 = 2;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _kernel = ADALN_PATH.guard(Some(true));
        let (x, m) = operands(4096, DType::BF16, &dev);
        let run = || {
            Tensor::cat(
                &[
                    ltx_rms_adaln(&x, 1e-6, &m[1], &m[0]).unwrap(),
                    ltx_head_adaln(&x, 1e-6, &m[1], &m[0]).unwrap(),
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
            "ltx adaln (bf16, inner 4096, per-token): {mismatches} of {} differ; on {on}, off {off}",
            f.len()
        );
        assert_eq!(mismatches, 0);
    }

    #[test]
    fn block_stack_layout_and_perturbation_policy_contract() {
        use candle_gen::block_stack::{BlockGroupKind, BlockPerturbationAction};

        let layout = super::AvDiT::block_stack_layout_for(48, 4, true);
        layout.validate().expect("valid LTX AV layout");
        assert_eq!(layout.architecture_id, "ltx_av");
        assert_eq!(layout.total_blocks(), 48);
        assert_eq!(layout.groups[0].kind, BlockGroupKind::CrossAttention);
        assert!(layout.is_streamable());

        let (stg_branch, stg_policy) = super::AvPerturbation::stg([7]).to_block_stack_policy();
        assert_eq!(
            stg_policy.action_for(7, stg_branch),
            BlockPerturbationAction::SkipSelfAttention
        );
        assert_eq!(
            stg_policy.action_for(8, stg_branch),
            BlockPerturbationAction::None
        );

        let (iso_branch, iso_policy) =
            super::AvPerturbation::modality_isolated().to_block_stack_policy();
        assert_eq!(
            iso_policy.action_for(0, iso_branch),
            BlockPerturbationAction::IsolateModality
        );
    }
}
