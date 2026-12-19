//! Krea 2 DiT building blocks — the reference `mmdit.py` modules: the sigmoid-**gated** GQA attention
//! (`Attention` + `QKNorm`), the `SwiGLU` FFN, the `+1` `RMSNorm`, the un-modulated `TextFusionBlock`,
//! the `DoubleSharedModulation` single-stream block, and the `TextFusionTransformer` layer aggregator.
//!
//! Every `RMSNorm` here computes `weight = scale + 1` in f32 (the reference stores the raw `scale`,
//! centered at 0 — verified against the real Turbo weights), distinct from boogu's apply-weight-directly
//! norms. Attention adds a `to_gate` projection: the post-attention output is multiplied by
//! `sigmoid(to_gate(x))` before `to_out`. Block gates (`pregate`/`postgate`) are raw (no activation).

use mlx_rs::fast::rms_norm;
use mlx_rs::ops::{add, split};
use mlx_rs::{Array, Dtype};

use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{
    sdpa_budgeted_bhsd, AttentionBudget, AttentionChunkAxis, AttentionOp, AttentionPlan,
    AttnInputs, AttnMask, AttnPolicy, AttnScale, CONSTRAINED_ATTN_SCORES_BUDGET,
};
use mlx_gen::gen_core::nag::AttnNag;
use mlx_gen::gen_core::phase::PhaseAdapterScale;
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::rope::apply_interleaved_rope;
use super::{join, repeat_kv};
use crate::quant::lin;

fn materialize_host_adapters(host: &mut impl AdaptableHost) -> Result<()> {
    for path in host.adaptable_paths() {
        let parts: Vec<&str> = path.split('.').collect();
        // SC-18319 — this walks EVERY projection, and `materialize_adapters` on an empty stack is a
        // no-op, so the PROBE half decides and the `&mut` is taken only where there is a stack to
        // evaluate. Resolving `&mut`-first would unfuse a whole model to evaluate nothing.
        if host
            .adaptable_facts(&parts)
            .is_some_and(|f| f.adapter_count > 0)
        {
            host.adaptable_mut(&parts)
                .expect("resolved through the probe above")
                .materialize_adapters()?;
        }
    }
    Ok(())
}

/// `1.0 + a`, broadcasting the scalar (the `(1 + scale)` modulation factor).
fn plus1(a: &Array) -> Result<Array> {
    Ok(add(a, Array::from_f32(1.0))?)
}

// ── `+1` RMSNorm ────────────────────────────────────────────────────────────────────────────
/// Reference `RMSNorm`: `F.rms_norm(x.float(), weight = scale.float() + 1.0)` then cast back. The
/// stored param is the raw `scale` (centered at 0); we pre-fold the `+1` into an f32 weight at load and
/// always reduce in f32 (the reference upcasts), preserving the input dtype on the way out.
#[derive(Clone)]
pub struct RmsScale {
    weight: Array, // f32, = scale + 1
    eps: f32,
}

impl RmsScale {
    pub fn from_weights(w: &Weights, key: &str, eps: f32) -> Result<Self> {
        // The base snapshot stores the raw `scale` (centered at 0) under `*.weight`; we fold the
        // reference `+1` here. The Krea pose-control overlay (sc-8465) instead stores the norm scale
        // PRE-FOLDED as `*.weight_p1` (= `scale + 1`, candle-gen's on-disk convention) — accept that
        // verbatim so the control branch loads the candle overlay DIRECTLY, with no offline convert
        // step. The base path is unchanged: a base snapshot has no `*.weight_p1`, so it always takes the
        // raw `*.weight` + fold branch below.
        if let Some(stem) = key.strip_suffix(".weight") {
            if let Some(folded) = w.get(&format!("{stem}.weight_p1")) {
                return Ok(Self {
                    weight: folded.as_dtype(Dtype::Float32)?,
                    eps,
                });
            }
        }
        let scale = w.require(key)?.as_dtype(Dtype::Float32)?;
        Ok(Self {
            weight: plus1(&scale)?,
            eps,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        let dt = x.dtype();
        let y = rms_norm(&x.as_dtype(Dtype::Float32)?, &self.weight, self.eps)?;
        Ok(y.as_dtype(dt)?)
    }

    pub(super) fn materialize_weights(&self) -> Result<()> {
        mlx_gen::exec_policy::materialize(&self.weight)?;
        Ok(())
    }
}

// ── Sigmoid-gated GQA attention (reference `Attention`) ─────────────────────────────────────
#[derive(Clone)]
pub struct GatedAttention {
    q: AdaptableLinear,
    k: AdaptableLinear,
    v: AdaptableLinear,
    gate: AdaptableLinear,
    o: AdaptableLinear,
    norm_q: RmsScale,
    norm_k: RmsScale,
    heads: i32,
    kv_heads: i32,
    head_dim: i32,
    scale: f32,
    /// SDPA-segment gradient checkpointing (sc-7577, training only; the z-image / Lens pattern). When
    /// `true`, attention is recomputed in backward. Large score domains use the shared whole-head
    /// recompute path, since the pinned Metal SDPA materializes scores in its training backward.
    /// Numerically identical; off in every inference path (default `false`), set by the trainer via
    /// [`Self::set_sdpa_checkpoint`] — which turns it OFF when whole-block checkpointing already covers
    /// the recompute.
    sdpa_checkpoint: bool,
}

fn checkpointed_training_attention(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    plan: AttentionPlan<'_>,
) -> Result<Array> {
    let shape = q.shape();
    let chunks = plan.budget.head_chunks(
        shape[0] as u64,
        shape[1] as u64,
        shape[2] as u64,
        k.shape()[2] as u64,
    );
    if chunks.chunks_heads() {
        return AttentionOp::attend_bhsd(
            q,
            k,
            v,
            scale,
            AttnMask::None,
            AttnPolicy::dense()
                .with_plan(plan)
                .with_chunk_axis(AttentionChunkAxis::HeadsRecomputed),
        );
    }
    let groups = q.shape()[1] / k.shape()[1];
    let k = mlx_gen::qkv::repeat_kv(k, groups, mlx_gen::qkv::RotationAxes::HeadMajor)?;
    let v = mlx_gen::qkv::repeat_kv(v, groups, mlx_gen::qkv::RotationAxes::HeadMajor)?;
    AttentionOp::attend_checkpointed(q, &k, &v, scale, AttnMask::None, true)
}

impl GatedAttention {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            q: lin(w, &join(prefix, "to_q"), false)?,
            k: lin(w, &join(prefix, "to_k"), false)?,
            v: lin(w, &join(prefix, "to_v"), false)?,
            gate: lin(w, &join(prefix, "to_gate"), false)?,
            o: lin(w, &join(prefix, "to_out.0"), false)?,
            norm_q: RmsScale::from_weights(w, &join(prefix, "norm_q.weight"), eps)?,
            norm_k: RmsScale::from_weights(w, &join(prefix, "norm_k.weight"), eps)?,
            heads,
            kv_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            sdpa_checkpoint: false,
        })
    }

    /// Toggle SDPA-segment gradient checkpointing (sc-7577, training only). See the field docs.
    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.sdpa_checkpoint = on;
    }

    /// Cast the projection weights to the training compute `dtype` in place (sc-7577). The `RmsScale`
    /// q/k norms stay f32 (they always reduce in f32). Inference never calls this.
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for p in [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.gate,
            &mut self.o,
        ] {
            p.cast_weights(dtype)?;
        }
        Ok(())
    }

    /// `x`: `[b, s, hidden]`. `rope`: `Some((cos, sin))` (`[1, s, head_dim/2]`) for the single-stream
    /// blocks; `None` for the text-fusion blocks (no positional encoding). Unmasked (B=1 full sequence).
    pub fn forward(&self, x: &Array, rope: Option<(&Array, &Array)>) -> Result<Array> {
        self.forward_budgeted(x, rope, AttentionPlan::UNBOUNDED)
    }

    /// Inference forward with request-scoped query-row chunking. Training keeps calling
    /// [`Self::forward`], so checkpointed SDPA never evaluates inside an autograd trace.
    pub fn forward_budgeted(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_budgeted_with_pag(x, rope, attention, None)
    }

    /// Inference forward with optional Perturbed-Attention Guidance (PAG, SW-7176).
    ///
    /// When `perturb_after_prefix` is `Some(prefix_len)`, prefix tokens `0..prefix_len` (`[ctx]` in
    /// T2I/img2img or `[ctx ; ref_latents…]` in Kontext edit) execute normal GQA attention over the
    /// full `[0..s]` key/value sequence, while target image tokens `prefix_len..s` replace their
    /// self-attention output with their own GQA-expanded value vectors `V_target` prior to
    /// `sigmoid(to_gate)` and `to_out`. When `None`, executes the unperturbed baseline unchanged.
    pub fn forward_budgeted_with_pag(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
    ) -> Result<Array> {
        self.forward_with_phase(x, rope, attention, perturb_after_prefix, None)
    }

    fn forward_with_phase(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        self.forward_guided(x, rope, attention, perturb_after_prefix, adapters, None)
    }

    fn forward_guided(
        &self,
        x: &Array,
        rope: Option<(&Array, &Array)>,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
        adapters: Option<&[PhaseAdapterScale]>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, s) = (sh[0], sh[1]);
        let q =
            self.q
                .forward_with_phase(x, adapters)?
                .reshape(&[b, s, self.heads, self.head_dim])?;
        let k = self.k.forward_with_phase(x, adapters)?.reshape(&[
            b,
            s,
            self.kv_heads,
            self.head_dim,
        ])?;
        let v = self.v.forward_with_phase(x, adapters)?.reshape(&[
            b,
            s,
            self.kv_heads,
            self.head_dim,
        ])?;
        let gate = self.gate.forward_with_phase(x, adapters)?; // [b, s, hidden]

        let q = self.norm_q.forward(&q)?;
        let k = self.norm_k.forward(&k)?;
        let (q, k) = match rope {
            Some((cos, sin)) => (
                apply_interleaved_rope(&q, cos, sin)?,
                apply_interleaved_rope(&k, cos, sin)?,
            ),
            None => (q, k),
        };

        let groups = self.heads / self.kv_heads;
        // Retain native grouped KV for the existing dense training attention checkpoint.
        // Ordinary inference, PAG and NAG preserve their prior explicitly expanded layout.
        let (k, v) = if self.sdpa_checkpoint && nag.is_none() && perturb_after_prefix.is_none() {
            (k, v)
        } else {
            (repeat_kv(&k, groups)?, repeat_kv(&v, groups)?)
        };

        let q = q.transpose_axes(&[0, 2, 1, 3])?; // [b, heads, s, hd]
        let k = k.transpose_axes(&[0, 2, 1, 3])?;
        let v = v.transpose_axes(&[0, 2, 1, 3])?;
        // SDPA — optionally inside an `mlx::checkpoint` segment (training memory hardening): the
        // backward recomputes the attention rather than retaining the seq² probability matrix.
        // Numerically identical to the retained path; off in inference.
        let o = if let Some(nag) = nag {
            mlx_gen::nag::attend(
                AttnInputs::new(&q, &k, &v).with_nag(nag),
                AttnPolicy::dense()
                    .with_plan(attention)
                    .with_scale(AttnScale::Explicit(self.scale)),
            )?
        } else if let Some(prefix_len) = perturb_after_prefix {
            pag_attention_bhsd(&q, &k, &v, self.scale, prefix_len, attention)?
        } else if self.sdpa_checkpoint {
            let plan = AttentionPlan {
                budget: AttentionBudget::from_score_elements(
                    attention
                        .budget
                        .max_score_elements()
                        .min(CONSTRAINED_ATTN_SCORES_BUDGET),
                    false,
                ),
                cancel: attention.cancel,
            };
            checkpointed_training_attention(&q, &k, &v, self.scale, plan)?
        } else {
            sdpa_budgeted_bhsd(&q, &k, &v, self.scale, None, attention)?
        };
        let o = o
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, s, self.heads * self.head_dim])?;

        // Sigmoid gate the attention output, then the shared output projection.
        let gated = mlx_gen::nn::sigmoid_gate(&o, &gate)?;
        self.o.forward_with_phase(&gated, adapters)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for p in [
            &mut self.q,
            &mut self.k,
            &mut self.v,
            &mut self.gate,
            &mut self.o,
        ] {
            p.quantize(bits, Some(crate::quant::GROUP_SIZE))?;
        }
        Ok(())
    }

    fn materialize_weights(&self) -> Result<()> {
        for projection in [&self.q, &self.k, &self.v, &self.gate, &self.o] {
            projection.materialize_weights()?;
        }
        self.norm_q.materialize_weights()?;
        self.norm_k.materialize_weights()
    }
}

/// LoRA/LoKr target routing for the gated attention (sc-7577 / sc-7578): the diffusers leaf names
/// `to_q`/`to_k`/`to_v`/`to_gate`/`to_out.0` (the trained-file naming an applied Krea LoRA uses).
impl AdaptableHost for GatedAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            // Diffusers leaf names (our converter/trainer) and the native Krea-2 names ai-toolkit
            // keys its LoRAs to (`wq`/`wk`/`wv`/`wo`/`gate`) are interchangeable aliases (sc-8185).
            ["to_q" | "wq"] => Some(&mut self.q),
            ["to_k" | "wk"] => Some(&mut self.k),
            ["to_v" | "wv"] => Some(&mut self.v),
            ["to_gate" | "gate"] => Some(&mut self.gate),
            ["to_out", "0"] | ["wo"] => Some(&mut self.o),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["to_q", "to_k", "to_v", "to_gate", "to_out.0"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }
}

// ── SwiGLU feed-forward (reference `SwiGLU`: `down(silu(gate(x)) * up(x))`) ──────────────────
#[derive(Clone)]
pub struct SwiGlu {
    gate: AdaptableLinear,
    up: AdaptableLinear,
    down: AdaptableLinear,
}

impl SwiGlu {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            gate: lin(w, &join(prefix, "gate"), false)?,
            up: lin(w, &join(prefix, "up"), false)?,
            down: lin(w, &join(prefix, "down"), false)?,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with_phase(x, None)
    }

    fn forward_with_phase(
        &self,
        x: &Array,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        let gated = mlx_gen::mlp::swiglu(
            &self.gate.forward_with_phase(x, adapters)?,
            &self.up.forward_with_phase(x, adapters)?,
        )?;
        self.down.forward_with_phase(&gated, adapters)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.gate.quantize(bits, Some(crate::quant::GROUP_SIZE))?;
        self.up.quantize(bits, Some(crate::quant::GROUP_SIZE))?;
        self.down.quantize(bits, Some(crate::quant::GROUP_SIZE))?;
        Ok(())
    }

    fn materialize_weights(&self) -> Result<()> {
        self.gate.materialize_weights()?;
        self.up.materialize_weights()?;
        self.down.materialize_weights()
    }

    /// Cast the projection weights to the training compute `dtype` in place (sc-7577).
    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.gate.cast_weights(dtype)?;
        self.up.cast_weights(dtype)?;
        self.down.cast_weights(dtype)?;
        Ok(())
    }
}

/// LoRA/LoKr target routing for the SwiGLU FFN (sc-7577 / sc-7578): leaves `gate`/`up`/`down`.
impl AdaptableHost for SwiGlu {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["gate"] => Some(&mut self.gate),
            ["up"] => Some(&mut self.up),
            ["down"] => Some(&mut self.down),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["gate", "up", "down"]
            .iter()
            .map(|s| s.to_string())
            .collect()
    }
}

// ── Un-modulated text-fusion block (reference `TextFusionBlock`) ─────────────────────────────
/// `x = x + attn(prenorm(x)); x = x + mlp(postnorm(x))`. No modulation, no RoPE.
#[derive(Clone)]
pub struct TextFusionBlock {
    prenorm: RmsScale,
    postnorm: RmsScale,
    attn: GatedAttention,
    mlp: SwiGlu,
}

impl TextFusionBlock {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<Self> {
        Ok(Self {
            prenorm: RmsScale::from_weights(w, &join(prefix, "norm1.weight"), eps)?,
            postnorm: RmsScale::from_weights(w, &join(prefix, "norm2.weight"), eps)?,
            attn: GatedAttention::from_weights(
                w,
                &join(prefix, "attn"),
                heads,
                kv_heads,
                head_dim,
                eps,
            )?,
            mlp: SwiGlu::from_weights(w, &join(prefix, "ff"))?,
        })
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with_phase(x, None)
    }

    fn forward_with_phase(
        &self,
        x: &Array,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        let attn = self.attn.forward_with_phase(
            &self.prenorm.forward(x)?,
            None,
            AttentionPlan::UNBOUNDED,
            None,
            adapters,
        )?;
        let x = add(x, &attn)?;
        Ok(add(
            &x,
            &self
                .mlp
                .forward_with_phase(&self.postnorm.forward(&x)?, adapters)?,
        )?)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn.quantize(bits)?;
        self.mlp.quantize(bits)
    }

    fn materialize_weights(&self) -> Result<()> {
        self.prenorm.materialize_weights()?;
        self.postnorm.materialize_weights()?;
        self.attn.materialize_weights()?;
        self.mlp.materialize_weights()
    }

    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attn.set_sdpa_checkpoint(on);
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        self.attn.cast_weights(dtype)?;
        self.mlp.cast_weights(dtype)
    }
}

/// LoRA target routing for a text-fusion block: `attn.{…}` / `ff.{…}` (sc-7577 / sc-7578).
impl AdaptableHost for TextFusionBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            // `ff` (diffusers) ≡ `mlp` (native ai-toolkit) (sc-8185).
            ["ff" | "mlp", rest @ ..] => self.mlp.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.extend(prefixed_paths("ff", &self.mlp));
        out
    }
}

// ── DoubleSharedModulation single-stream block (reference `SingleStreamBlock`) ──────────────
/// `mod(tvec) = tvec + scale_shift_table` → 6 chunks `(prescale, preshift, pregate, postscale,
/// postshift, postgate)`; then
/// `x += pregate · attn((1+prescale)·prenorm(x) + preshift)` and
/// `x += postgate · mlp((1+postscale)·postnorm(x) + postshift)`. Gates are raw (no activation).
#[derive(Clone)]
pub struct SingleStreamBlock {
    scale_shift_table: Array, // [1, 1, 6·hidden]
    native_training_modulation: bool,
    prenorm: RmsScale,
    postnorm: RmsScale,
    attn: GatedAttention,
    mlp: SwiGlu,
}

/// Perturbed-Attention Guidance (PAG) over already GQA-expanded `[b, heads, s, hd]` tensors (SW-7176).
///
/// Prefix queries `0..prefix_len` (`[ctx]` or `[ctx ; ref_latents…]`) run full unperturbed SDPA
/// against all keys and values `0..s`; target image tokens `prefix_len..s` bypass `softmax(Q Kᵀ)`
/// and receive identity self-attention `V_target = v[:, :, prefix_len.., :]`.
pub(crate) fn pag_attention_bhsd(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    prefix_len: i32,
    attention: AttentionPlan<'_>,
) -> Result<Array> {
    let s = q.shape()[2];
    if prefix_len < 0 || prefix_len >= s {
        return Err(mlx_gen::Error::Msg(format!(
            "krea PAG: prefix_len {prefix_len} out of bounds for sequence length {s} (target slice must be non-empty)"
        )));
    }
    AttentionOp::attend_bhsd_pag(
        q,
        k,
        v,
        scale,
        prefix_len as usize,
        AttnMask::None,
        AttnPolicy::dense().with_plan(attention),
    )
}

impl SingleStreamBlock {
    /// Whether this block's linear projections hold a packed Q4/Q8 quantized base (`SW-7436`).
    pub(crate) fn is_quantized(&self) -> bool {
        self.attn.q.is_quantized() || self.mlp.gate.is_quantized()
    }
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        hidden: i32,
        eps: f32,
    ) -> Result<Self> {
        // Stored `[6, hidden]`; flatten row-major to `[1, 1, 6·hidden]` so a single broadcast-add onto
        // `tvec` (`[b, 1, 6·hidden]`) and a 6-way split reproduce the reference's `chunk(6, -1)` order.
        let sst = w
            .require(&join(prefix, "scale_shift_table"))?
            .reshape(&[1, 1, 6 * hidden])?;
        Ok(Self {
            scale_shift_table: sst,
            native_training_modulation: false,
            prenorm: RmsScale::from_weights(w, &join(prefix, "norm1.weight"), eps)?,
            postnorm: RmsScale::from_weights(w, &join(prefix, "norm2.weight"), eps)?,
            attn: GatedAttention::from_weights(
                w,
                &join(prefix, "attn"),
                heads,
                kv_heads,
                head_dim,
                eps,
            )?,
            mlp: SwiGlu::from_weights(w, &join(prefix, "ff"))?,
        })
    }

    /// `x`: `[b, s, hidden]`, `tvec`: `[b, 1, 6·hidden]` (shared `time_mod_proj` output), `cos`/`sin`:
    /// `[1, s, head_dim/2]`.
    pub fn forward(&self, x: &Array, tvec: &Array, cos: &Array, sin: &Array) -> Result<Array> {
        self.forward_budgeted(x, tvec, cos, sin, AttentionPlan::UNBOUNDED)
    }

    pub(crate) fn forward_budgeted(
        &self,
        x: &Array,
        tvec: &Array,
        cos: &Array,
        sin: &Array,
        attention: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_budgeted_with_pag(x, tvec, cos, sin, attention, None)
    }

    pub(crate) fn forward_budgeted_with_pag(
        &self,
        x: &Array,
        tvec: &Array,
        cos: &Array,
        sin: &Array,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
    ) -> Result<Array> {
        self.forward_with_phase(x, tvec, cos, sin, attention, perturb_after_prefix, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_with_phase(
        &self,
        x: &Array,
        tvec: &Array,
        cos: &Array,
        sin: &Array,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        self.forward_guided(
            x,
            tvec,
            cos,
            sin,
            attention,
            perturb_after_prefix,
            adapters,
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn forward_guided(
        &self,
        x: &Array,
        tvec: &Array,
        cos: &Array,
        sin: &Array,
        attention: AttentionPlan<'_>,
        perturb_after_prefix: Option<i32>,
        adapters: Option<&[PhaseAdapterScale]>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Array> {
        let m = add(tvec, &self.scale_shift_table)?; // [b, 1, 6·hidden]
        let m = split(&m, 6, 2)?; // 6 × [b, 1, hidden]
        let (prescale, preshift, pregate) = (&m[0], &m[1], &m[2]);
        let (postscale, postshift, postgate) = (&m[3], &m[4], &m[5]);

        let pre = mlx_gen::nn::modulate(
            &self.prenorm.forward(x)?,
            prescale,
            preshift,
            self.native_training_modulation,
        )?;
        let attn = self.attn.forward_guided(
            &pre,
            Some((cos, sin)),
            attention,
            perturb_after_prefix,
            adapters,
            nag,
        )?;
        let x = mlx_gen::nn::gated(x, pregate, &attn)?;

        let post = mlx_gen::nn::modulate(
            &self.postnorm.forward(&x)?,
            postscale,
            postshift,
            self.native_training_modulation,
        )?;
        let mlp = self.mlp.forward_with_phase(&post, adapters)?;
        mlx_gen::nn::gated(&x, postgate, &mlp)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attn.quantize(bits)?;
        self.mlp.quantize(bits)
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        mlx_gen::exec_policy::materialize(&self.scale_shift_table)?;
        self.prenorm.materialize_weights()?;
        self.postnorm.materialize_weights()?;
        self.attn.materialize_weights()?;
        self.mlp.materialize_weights()
    }

    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        self.attn.set_sdpa_checkpoint(on);
    }

    /// Match Krea's reference Python scalar promotion for the explicit training compute dtype.
    /// A strong f32 tensor literal would promote every bf16 block activation and matmul.
    pub(crate) fn set_native_training_modulation(&mut self, on: bool) {
        self.native_training_modulation = on;
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        if self.scale_shift_table.dtype() != dtype {
            self.scale_shift_table = self.scale_shift_table.as_dtype(dtype)?;
        }
        self.attn.cast_weights(dtype)?;
        self.mlp.cast_weights(dtype)
    }

    pub(crate) fn materialize_adapters(&mut self) -> Result<()> {
        materialize_host_adapters(self)
    }
}

/// LoRA target routing for a single-stream block: `attn.{…}` / `ff.{…}` (sc-7577 / sc-7578) — the
/// trainable attention + FFN projections. The `scale_shift_table` / norms are not adapter targets.
impl AdaptableHost for SingleStreamBlock {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attn", rest @ ..] => self.attn.adaptable_mut(rest),
            // `ff` (diffusers) ≡ `mlp` (native ai-toolkit) (sc-8185).
            ["ff" | "mlp", rest @ ..] => self.mlp.adaptable_mut(rest),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attn", &self.attn);
        out.extend(prefixed_paths("ff", &self.mlp));
        out
    }
}

// ── TextFusionTransformer (reference `TextFusionTransformer`) ────────────────────────────────
/// Aggregates the `num_layers` stacked Qwen3-VL hidden states into one conditioning stream:
/// `layerwise_blocks` attend across the layer axis (per token) → `projector` collapses `num_layers→1`
/// → `refiner_blocks` attend across the token axis.
#[derive(Clone)]
pub struct TextFusionTransformer {
    layerwise: Vec<TextFusionBlock>,
    projector: AdaptableLinear, // Linear(num_layers → 1), no bias
    refiner: Vec<TextFusionBlock>,
}

impl TextFusionTransformer {
    pub fn from_weights(
        w: &Weights,
        num_layerwise: usize,
        num_refiner: usize,
        heads: i32,
        kv_heads: i32,
        head_dim: i32,
        eps: f32,
    ) -> Result<Self> {
        let block = |i: usize, kind: &str| {
            TextFusionBlock::from_weights(
                w,
                &format!("text_fusion.{kind}.{i}"),
                heads,
                kv_heads,
                head_dim,
                eps,
            )
        };
        Ok(Self {
            layerwise: (0..num_layerwise)
                .map(|i| block(i, "layerwise_blocks"))
                .collect::<Result<_>>()?,
            projector: lin(w, "text_fusion.projector", false)?,
            refiner: (0..num_refiner)
                .map(|i| block(i, "refiner_blocks"))
                .collect::<Result<_>>()?,
        })
    }

    /// `x`: `[b, n_tokens, num_layers, txt_dim]` (the stacked select-layer hidden states). Returns the
    /// fused conditioning `[b, n_tokens, txt_dim]`.
    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.forward_with_phase(x, None)
    }

    pub(crate) fn forward_with_phase(
        &self,
        x: &Array,
        adapters: Option<&[PhaseAdapterScale]>,
    ) -> Result<Array> {
        let sh = x.shape();
        let (b, n_tok, n_layers, d) = (sh[0], sh[1], sh[2], sh[3]);

        // Layerwise attention: each token's `num_layers` stack is a sequence (batch = b·n_tokens).
        let mut h = x.reshape(&[b * n_tok, n_layers, d])?;
        for blk in &self.layerwise {
            h = blk.forward_with_phase(&h, adapters)?;
        }

        // `(b n_tok) n_layers d -> b n_tok d n_layers`, project `num_layers → 1`, drop the axis.
        let h = h
            .reshape(&[b, n_tok, n_layers, d])?
            .transpose_axes(&[0, 1, 3, 2])?; // [b, n_tok, d, n_layers]
        let h = self
            .projector
            .forward_with_phase(&h.reshape(&[b * n_tok * d, n_layers])?, adapters)?; // [b·n_tok·d, 1]
        let mut h = h.reshape(&[b, n_tok, d])?;

        // Token-axis refinement.
        for blk in &self.refiner {
            h = blk.forward_with_phase(&h, adapters)?;
        }
        Ok(h)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        for b in &mut self.layerwise {
            b.quantize(bits)?;
        }
        for b in &mut self.refiner {
            b.quantize(bits)?;
        }
        Ok(())
    }

    pub(crate) fn materialize_weights(&self) -> Result<()> {
        for block in &self.layerwise {
            block.materialize_weights()?;
        }
        self.projector.materialize_weights()?;
        for block in &self.refiner {
            block.materialize_weights()?;
        }
        Ok(())
    }

    pub fn set_sdpa_checkpoint(&mut self, on: bool) {
        for b in &mut self.layerwise {
            b.set_sdpa_checkpoint(on);
        }
        for b in &mut self.refiner {
            b.set_sdpa_checkpoint(on);
        }
    }

    pub fn cast_weights(&mut self, dtype: Dtype) -> Result<()> {
        for b in &mut self.layerwise {
            b.cast_weights(dtype)?;
        }
        self.projector.cast_weights(dtype)?;
        for b in &mut self.refiner {
            b.cast_weights(dtype)?;
        }
        Ok(())
    }

    pub(crate) fn materialize_adapters(&mut self) -> Result<()> {
        // `projector` is routable for explicit adapter files but is not enumerated by
        // `adaptable_paths`; include it explicitly so its payload cannot escape the pin guard.
        self.projector.materialize_adapters()?;
        materialize_host_adapters(self)
    }
}

/// LoRA target routing for the text-fusion aggregator (sc-7577 / sc-7578): the per-block attention +
/// FFN of the `layerwise_blocks` / `refiner_blocks`, plus the `projector` collapse linear.
impl AdaptableHost for TextFusionTransformer {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["layerwise_blocks", n, rest @ ..] => self
                .layerwise
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["refiner_blocks", n, rest @ ..] => self
                .refiner
                .get_mut(n.parse::<usize>().ok()?)?
                .adaptable_mut(rest),
            ["projector"] => Some(&mut self.projector),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = Vec::new();
        for (i, b) in self.layerwise.iter().enumerate() {
            out.extend(prefixed_paths(&format!("layerwise_blocks.{i}"), b));
        }
        for (i, b) in self.refiner.iter().enumerate() {
            out.extend(prefixed_paths(&format!("refiner_blocks.{i}"), b));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mlx_rs::ops::concatenate_axis;

    #[test]
    fn bf16_modulation_does_not_require_fp32_activation_promotion() {
        use mlx_gen::OpModeGuard;
        let _mode = OpModeGuard::enter(mlx_gen::OpMode::Composable);
        let x = Array::from_slice(&[0.5f32, -0.75], &[1, 1, 2])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let scale = Array::from_slice(&[0.25f32, -0.125], &[1, 1, 2])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let shift = Array::from_slice(&[0.125f32, 0.25], &[1, 1, 2])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        let legacy = mlx_gen::nn::modulate(&x, &scale, &shift, false).unwrap();
        let native = mlx_gen::nn::modulate(&x, &scale, &shift, true).unwrap();
        assert_eq!(legacy.dtype(), Dtype::Float32);
        assert_eq!(native.dtype(), Dtype::Bfloat16);
        let weight = Array::from_slice(&[1.0f32, 0.0, 0.0, 1.0], &[2, 2])
            .as_dtype(Dtype::Bfloat16)
            .unwrap();
        assert_eq!(
            mlx_rs::ops::matmul(&legacy, &weight).unwrap().dtype(),
            Dtype::Float32
        );
        assert_eq!(
            mlx_rs::ops::matmul(&native, &weight).unwrap().dtype(),
            Dtype::Bfloat16
        );
        let expected = Array::from_slice(&[0.75f32, -0.40625], &[1, 1, 2]);
        let actual = native.as_dtype(Dtype::Float32).unwrap();
        assert_eq!(
            actual
                .subtract(&expected)
                .unwrap()
                .abs()
                .unwrap()
                .max(None)
                .unwrap()
                .item::<f32>(),
            0.0
        );
    }

    #[test]
    fn dense_training_attention_head_chunks_preserve_values_and_gradients() {
        // Two complete heads per call. The MHA case has a one-head final chunk;
        // the GQA case splits a three-query-head group across chunk boundaries.
        let plan = AttentionPlan::budgeted(AttentionBudget::from_score_elements(162, false));
        for (q_heads, kv_heads) in [(5, 5), (6, 2)] {
            let inputs = [(3, q_heads), (7, kv_heads), (11, kv_heads), (13, q_heads)].map(
                |(seed, heads)| {
                    let data: Vec<f32> = (0..heads * 9 * 8)
                        .map(|i| (((i * seed + 5) % 37) as f32 - 18.0) / 19.0)
                        .collect();
                    Array::from_slice(&data, &[1, heads, 9, 8])
                },
            );
            for (dtype, tolerance) in [(Dtype::Float32, 1e-5), (Dtype::Bfloat16, 0.02)] {
                let arrays = inputs.each_ref().map(|a| a.as_dtype(dtype).unwrap());
                let primals = &arrays[..3];
                let cotangents = &arrays[3..];
                let (full, full_grads) = mlx_rs::transforms::vjp(
                    |xs| {
                        vec![checkpointed_training_attention(
                            &xs[0],
                            &xs[1],
                            &xs[2],
                            0.25,
                            AttentionPlan::UNBOUNDED,
                        )
                        .unwrap()]
                    },
                    primals,
                    cotangents,
                )
                .unwrap();
                let (chunked, chunked_grads) = mlx_rs::transforms::vjp(
                    |xs| {
                        vec![
                            checkpointed_training_attention(&xs[0], &xs[1], &xs[2], 0.25, plan)
                                .unwrap(),
                        ]
                    },
                    primals,
                    cotangents,
                )
                .unwrap();
                for (index, (a, b)) in full
                    .iter()
                    .chain(&full_grads)
                    .zip(chunked.iter().chain(&chunked_grads))
                    .enumerate()
                {
                    let a = a.as_dtype(Dtype::Float32).unwrap();
                    let b = b.as_dtype(Dtype::Float32).unwrap();
                    let diff = a
                        .subtract(&b)
                        .unwrap()
                        .abs()
                        .unwrap()
                        .max(None)
                        .unwrap()
                        .item::<f32>();
                    assert!(
                    diff <= tolerance,
                    "{dtype:?} {q_heads}Q/{kv_heads}KV attention output/gradient index {index} max diff {diff}"
                );
                }
            }
        }
    }

    /// A dense `[out, in]` weight at `key` (values irrelevant — these tests route by shape, never
    /// forward), so each projection gets a distinct `out` dim we can match on.
    fn put(w: &mut Weights, key: &str, out: i32, in_: i32) {
        let n = (out * in_) as usize;
        w.insert(key, Array::from_slice(&vec![0f32; n], &[out, in_]));
    }

    /// A `GatedAttention` whose five projections have distinct output dims (q=11, k=12, v=13,
    /// gate=14, o=15), so [`AdaptableLinear::base_shape`]`()[0]` identifies which projection a path
    /// resolved to.
    fn gated() -> GatedAttention {
        let mut w = Weights::empty();
        put(&mut w, "to_q.weight", 11, 8);
        put(&mut w, "to_k.weight", 12, 8);
        put(&mut w, "to_v.weight", 13, 8);
        put(&mut w, "to_gate.weight", 14, 8);
        put(&mut w, "to_out.0.weight", 15, 8);
        w.insert("norm_q.weight", Array::from_slice(&[0f32; 4], &[4]));
        w.insert("norm_k.weight", Array::from_slice(&[0f32; 4], &[4]));
        GatedAttention::from_weights(&w, "", 2, 1, 4, 1e-6).unwrap()
    }

    /// sc-8185: the native ai-toolkit (ostris) attn leaf names (`wq`/`wk`/`wv`/`wo`/`gate`) must
    /// route to the *same* projections as the diffusers names our converter/trainer emit — in
    /// particular `wo` → `to_out.0`. Distinct output dims prove correct routing, not just a match.
    #[test]
    fn gated_attention_accepts_native_aitoolkit_aliases() {
        for (canon, native, out) in [
            (["to_q"].as_slice(), ["wq"].as_slice(), 11),
            (["to_k"].as_slice(), ["wk"].as_slice(), 12),
            (["to_v"].as_slice(), ["wv"].as_slice(), 13),
            (["to_gate"].as_slice(), ["gate"].as_slice(), 14),
            (["to_out", "0"].as_slice(), ["wo"].as_slice(), 15),
        ] {
            let mut a = gated();
            assert_eq!(
                a.adaptable_mut(canon).unwrap().base_shape()[0],
                out,
                "canonical {canon:?} routed to the wrong projection"
            );
            assert_eq!(
                a.adaptable_mut(native).unwrap().base_shape()[0],
                out,
                "native {native:?} must route to the same projection as {canon:?}"
            );
        }
    }

    #[test]
    fn gated_attention_rejects_unknown_leaf() {
        assert!(gated().adaptable_mut(&["nope"]).is_none());
    }

    /// sc-8465 / F-074: `RmsScale::from_weights` accepts EITHER the base snapshot's raw `*.weight`
    /// (folded `+1` at load) OR the Krea control overlay's pre-folded `*.weight_p1` (`= scale + 1`, used
    /// verbatim), so the pose branch loads the candle overlay directly. Both must yield the SAME
    /// effective weight. PRECEDENCE (F-074): `*.weight_p1` WINS when present — it is the overlay's
    /// explicit pre-folded convention, and the code checks it first (a base snapshot simply never carries
    /// it, so base loading is unaffected). The earlier doc claimed the pre-folded variant won "only when
    /// the raw one is absent", which contradicted the code and went untested for the both-present case.
    #[test]
    fn rms_scale_accepts_raw_weight_or_prefolded_weight_p1() {
        // raw scale [1.5, -0.5] under `*.weight` → effective weight = scale + 1 = [2.5, 0.5].
        let mut raw = Weights::empty();
        raw.insert("n.weight", Array::from_slice(&[1.5f32, -0.5], &[2]));
        let from_raw = RmsScale::from_weights(&raw, "n.weight", 1e-5).unwrap();

        // pre-folded [2.5, 0.5] under `*.weight_p1` → used verbatim (already scale + 1).
        let mut folded = Weights::empty();
        folded.insert("n.weight_p1", Array::from_slice(&[2.5f32, 0.5], &[2]));
        let from_folded = RmsScale::from_weights(&folded, "n.weight", 1e-5).unwrap();

        assert_eq!(from_raw.weight.as_slice::<f32>(), &[2.5f32, 0.5]);
        assert_eq!(from_folded.weight.as_slice::<f32>(), &[2.5f32, 0.5]);

        // BOTH present (F-074): `*.weight_p1` wins verbatim — the raw `*.weight` is NOT re-folded. Here
        // the raw scale is 1.0 (→ would fold to 2.0) but the pre-folded value 5.0 is used as-is, pinning
        // the documented precedence.
        let mut both = Weights::empty();
        both.insert("n.weight", Array::from_slice(&[1.0f32, 1.0], &[2]));
        both.insert("n.weight_p1", Array::from_slice(&[5.0f32, 5.0], &[2]));
        let from_both = RmsScale::from_weights(&both, "n.weight", 1e-5).unwrap();
        assert_eq!(
            from_both.weight.as_slice::<f32>(),
            &[5.0f32, 5.0],
            "weight_p1 must win when both are present (used verbatim, raw not re-folded)"
        );

        // Missing both → the canonical MissingTensor error on the raw key (not a silent `_p1` miss).
        assert!(RmsScale::from_weights(&Weights::empty(), "n.weight", 1e-5).is_err());
    }

    #[test]
    fn pag_attention_preserves_prefix_and_refs_while_replacing_target_with_expanded_v() {
        // Krea 2's exact 48Q / 12KV GQA ratio (groups = 4). Test T2I (prefix = ctx) and 1–2 ref
        // Kontext edit (prefix = ctx + n_refs * img_len).
        let (b, nh, nkv, hd) = (1i32, 48i32, 12i32, 4i32);
        let groups = nh / nkv;
        let cap_len = 3i32;
        let img_len = 4i32;
        for n_refs in [0i32, 1, 2] {
            let prefix_len = cap_len + n_refs * img_len;
            let s = prefix_len + img_len;
            let q_vals: Vec<f32> = (0..(b * s * nh * hd))
                .map(|i| ((i * 13 + 7) % 97) as f32 * 0.03 - 1.4)
                .collect();
            let k_vals: Vec<f32> = (0..(b * s * nkv * hd))
                .map(|i| ((i * 17 + 3) % 89) as f32 * 0.025 - 1.1)
                .collect();
            // Tag each (token t, kv_head g, dim d) distinctly so head-group ordering is exact.
            let mut v_vals = Vec::with_capacity((b * s * nkv * hd) as usize);
            for t in 0..s {
                for g in 0..nkv {
                    for d in 0..hd {
                        v_vals.push(100.0 * (t as f32) + 1.0 * (g as f32) + 0.1 * (d as f32));
                    }
                }
            }
            let q = Array::from_slice(&q_vals, &[b, s, nh, hd])
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap();
            let k = repeat_kv(&Array::from_slice(&k_vals, &[b, s, nkv, hd]), groups)
                .unwrap()
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap();
            let v = repeat_kv(&Array::from_slice(&v_vals, &[b, s, nkv, hd]), groups)
                .unwrap()
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap();

            let full = sdpa_budgeted_bhsd(&q, &k, &v, 0.5, None, AttentionPlan::UNBOUNDED).unwrap();
            let perturbed =
                pag_attention_bhsd(&q, &k, &v, 0.5, prefix_len, AttentionPlan::UNBOUNDED).unwrap();

            // Also exercise under query-row chunking (`AttentionPlan::budgeted`).
            let bounded = AttentionPlan::budgeted(
                mlx_gen::attention::AttentionBudget::from_score_elements((nh * s) as u64, false),
            );
            let perturbed_chunked =
                pag_attention_bhsd(&q, &k, &v, 0.5, prefix_len, bounded).unwrap();

            // Scramble Q_target and verify perturbed output is invariant to Q_target!
            let q_prefix = q.split_axis(&[prefix_len], 2).unwrap().swap_remove(0);
            let q_target_alt = Array::from_slice(
                &vec![99.0f32; (b * nh * img_len * hd) as usize],
                &[b, nh, img_len, hd],
            );
            let q_alt = concatenate_axis(&[&q_prefix, &q_target_alt], 2).unwrap();
            let perturbed_alt =
                pag_attention_bhsd(&q_alt, &k, &v, 0.5, prefix_len, AttentionPlan::UNBOUNDED)
                    .unwrap();

            // `split_axis` / `transpose_axes` produce strided views; MLX's `as_slice` reads linear
            // storage ignoring strides, so materialize contiguous row-major buffers before slicing.
            let full_prefix = full
                .split_axis(&[prefix_len], 2)
                .unwrap()
                .swap_remove(0)
                .reshape(&[-1])
                .unwrap();
            let pert_parts = perturbed.split_axis(&[prefix_len], 2).unwrap();
            let pert_prefix = pert_parts[0].reshape(&[-1]).unwrap();
            let pert_target = pert_parts[1].reshape(&[-1]).unwrap();
            let expected_v_target = v
                .split_axis(&[prefix_len], 2)
                .unwrap()
                .swap_remove(1)
                .reshape(&[-1])
                .unwrap();
            let pert_flat = perturbed.reshape(&[-1]).unwrap();
            let pert_alt_flat = perturbed_alt.reshape(&[-1]).unwrap();
            let pert_chunked_flat = perturbed_chunked.reshape(&[-1]).unwrap();
            let target_bshd = pert_parts[1]
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap()
                .reshape(&[-1])
                .unwrap();
            mlx_rs::transforms::eval([
                &full_prefix,
                &pert_prefix,
                &pert_target,
                &expected_v_target,
                &pert_flat,
                &pert_alt_flat,
                &pert_chunked_flat,
                &target_bshd,
            ])
            .unwrap();

            // 1) Prefix ([ctx] and [ref_latents...]) matches unperturbed SDPA.
            for (got, want) in pert_prefix
                .as_slice::<f32>()
                .iter()
                .zip(full_prefix.as_slice::<f32>())
            {
                assert!(
                    (got - want).abs() < 1e-5,
                    "n_refs={n_refs}: prefix mismatch {got} != {want}"
                );
            }
            let peak = pert_flat
                .as_slice::<f32>()
                .iter()
                .fold(0f32, |m, &x| m.max(x.abs()))
                .max(1e-6);
            for (got, want) in pert_chunked_flat
                .as_slice::<f32>()
                .iter()
                .zip(pert_flat.as_slice::<f32>())
            {
                assert!(
                    (got - want).abs() / peak < 1e-3,
                    "n_refs={n_refs}: chunked mismatch {got} != {want} (peak={peak})"
                );
            }
            // 2) Target tokens equal expanded V_target bit-for-bit, with head h reading kv head h/4.
            assert_eq!(
                pert_target.as_slice::<f32>(),
                expected_v_target.as_slice::<f32>()
            );
            assert_eq!(pert_flat.as_slice::<f32>(), pert_alt_flat.as_slice::<f32>());
            let target_slice = target_bshd.as_slice::<f32>();
            for t_rel in 0..img_len {
                let t_abs = prefix_len + t_rel;
                for h in 0..nh {
                    let expected_kv_head = h / groups;
                    for d in 0..hd {
                        let idx = ((t_rel * nh + h) * hd + d) as usize;
                        let want = 100.0 * (t_abs as f32)
                            + 1.0 * (expected_kv_head as f32)
                            + 0.1 * (d as f32);
                        assert!(
                            (target_slice[idx] - want).abs() < 1e-5,
                            "head {h} must read kv head {expected_kv_head}: got {}, want {want}",
                            target_slice[idx]
                        );
                    }
                }
            }

            // Out-of-bounds prefix_len >= s must error cleanly.
            assert!(pag_attention_bhsd(&q, &k, &v, 0.5, s, AttentionPlan::UNBOUNDED).is_err());
            assert!(pag_attention_bhsd(&q, &k, &v, 0.5, -1, AttentionPlan::UNBOUNDED).is_err());
        }
    }
}
