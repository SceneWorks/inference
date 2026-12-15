//! Ideogram 4 DiT block: attention + SwiGLU MLP with AdaLN "sandwich" norms (a pre-norm scaled by
//! `1+scale`, a post-norm gated by `tanh(gate)`), full segment-masked attention, per-head q/k
//! RMSNorm, and interleaved 3D MRoPE. Port of `Ideogram4Attention` / `Ideogram4MLP` /
//! `Ideogram4TransformerBlock`.

use mlx_rs::fast::rms_norm;
use mlx_rs::ops::split;
use mlx_rs::Array;

use mlx_gen::adapters::{prefixed_paths, AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{
    AttentionChunkAxis, AttentionOp, AttentionPlan, AttnInputs, AttnMask, AttnPolicy, AttnScale,
};
use mlx_gen::gen_core::nag::AttnNag;
use mlx_gen::qkv::{
    self, AttnPrepSpec, QkNormSpec, QkvSource, RopeSpec, RopeStyle, RopeTables, RotationAxes,
};
use mlx_gen::weights::Weights;
use mlx_gen::Result;

use super::{join, lin};

// ── Attention ────────────────────────────────────────────────────────────────────────────
#[derive(Clone)]
pub struct Ideogram4Attention {
    qkv: AttentionProjections,
    o: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
    eps: f32,
}

#[derive(Clone)]
enum AttentionProjections {
    Fused(Box<AdaptableLinear>),
    Split(Box<[AdaptableLinear; 3]>),
}

impl Ideogram4Attention {
    pub fn from_weights(w: &Weights, prefix: &str, num_heads: i32, head_dim: i32) -> Result<Self> {
        Self::from_layout(w, prefix, num_heads, head_dim, false)
    }

    fn from_layout(
        w: &Weights,
        prefix: &str,
        num_heads: i32,
        head_dim: i32,
        diffusers: bool,
    ) -> Result<Self> {
        let proj = |name| lin(w, &join(prefix, name), false);
        let (qkv, o) = if diffusers {
            (
                AttentionProjections::Split(Box::new([
                    proj("to_q")?,
                    proj("to_k")?,
                    proj("to_v")?,
                ])),
                proj("to_out.0")?,
            )
        } else {
            (
                AttentionProjections::Fused(Box::new(proj("qkv")?)),
                proj("o")?,
            )
        };
        Ok(Self {
            qkv,
            o,
            norm_q: w.require(&join(prefix, "norm_q.weight"))?.clone(),
            norm_k: w.require(&join(prefix, "norm_k.weight"))?.clone(),
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
            eps: 1e-5,
        })
    }

    /// `x`: `[B, L, hidden]`; `cos`/`sin`: `[B, L, head_dim]`; `mask`: optional additive `[B, 1, L, L]`.
    /// `None` = no attention mask (the packed Ideogram sequence is a single segment, so the additive
    /// segment mask is identically zero — `logit + 0 == logit` — and is skipped rather than built and
    /// added; F-029).
    pub fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
    ) -> Result<Array> {
        self.forward_with_attention(x, cos, sin, mask, AttentionPlan::UNBOUNDED)
    }

    /// As [`Self::forward`] with a bounded [`AttentionPlan`] routed through [`AttentionOp`]
    /// (OPT-10). `AttentionPlan::UNBOUNDED` is byte-identical to [`Self::forward`].
    pub fn forward_with_attention(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_guided(x, cos, sin, mask, attention_plan, None)
    }

    /// As [`Self::forward_with_attention`] over packed prompt branches (SW-7519): with `nag` the
    /// shared op attends each branch over its own rows. The segment `mask` spans the packed rows,
    /// so the op applies it to both branches.
    pub(crate) fn forward_guided(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
        attention_plan: AttentionPlan<'_>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Array> {
        // SC-18319 — the shared prologue. Ideogram's knob selection: fused packed QKV (knob 9),
        // per-head q/k RMSNorm after the head split (knob 1), **half-split** `rotate_half` rotation
        // over FULL-width `[B, L, head_dim]` tables (knob 2 — deliberately NOT the adjacent-pair
        // convention Lens/Mage use), applied head-major (after the SDPA transpose), and a single
        // stream (no join, so knob 11 does not apply).
        let spec = AttnPrepSpec::new(self.num_heads, self.head_dim)
            .with_qk_norm(QkNormSpec::per_head(&self.norm_q, &self.norm_k, self.eps))
            .with_rope(RopeSpec {
                style: RopeStyle::RotateHalf,
                q: Some(RopeTables::new(cos, sin)),
                k: Some(RopeTables::new(cos, sin)),
                ..RopeSpec::default()
            })
            .with_rotation_axes(RotationAxes::HeadMajor);
        let heads = match &self.qkv {
            AttentionProjections::Fused(qkv) => {
                qkv::prepare(QkvSource::Packed(&qkv.forward(x)?), &spec)?
            }
            AttentionProjections::Split(proj) => qkv::prepare(
                QkvSource::Separate {
                    q: &proj[0].forward(x)?,
                    k: &proj[1].forward(x)?,
                    v: &proj[2].forward(x)?,
                },
                &spec,
            )?,
        };
        let (q, k, v) = (heads.q, heads.k, heads.v);

        let mask = mask.map(|m| m.as_dtype(q.dtype())).transpose()?;
        let attn_mask = mask.as_ref().map_or(AttnMask::None, AttnMask::Additive);
        let policy = AttnPolicy::dense()
            .with_plan(attention_plan)
            .with_chunk_axis(AttentionChunkAxis::QueryRows);
        let o = match nag {
            // NAG (SW-7519): the shared op attends each prompt branch over its own rows.
            Some(nag) => mlx_gen::nag::attend(
                AttnInputs::new(&q, &k, &v)
                    .with_mask(attn_mask)
                    .with_nag(nag),
                policy.with_scale(AttnScale::Explicit(self.scale)),
            )?,
            None => AttentionOp::attend_bhsd(&q, &k, &v, self.scale, attn_mask, policy)?,
        };
        self.o.forward(&qkv::merge_heads(&o)?)
    }

    pub fn is_quantized(&self) -> bool {
        let qkv = match &self.qkv {
            AttentionProjections::Fused(proj) => proj.is_quantized(),
            AttentionProjections::Split(proj) => proj.iter().any(AdaptableLinear::is_quantized),
        };
        qkv || self.o.is_quantized()
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        match &mut self.qkv {
            AttentionProjections::Fused(proj) => proj.quantize(bits, None)?,
            AttentionProjections::Split(proj) => {
                for linear in proj.iter_mut() {
                    linear.quantize(bits, None)?;
                }
            }
        };
        self.o.quantize(bits, None)?;
        Ok(())
    }
}

impl AdaptableHost for Ideogram4Attention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match (&mut self.qkv, path) {
            (AttentionProjections::Fused(proj), ["qkv"]) => Some(proj),
            (AttentionProjections::Split(proj), ["to_q"]) => Some(&mut proj[0]),
            (AttentionProjections::Split(proj), ["to_k"]) => Some(&mut proj[1]),
            (AttentionProjections::Split(proj), ["to_v"]) => Some(&mut proj[2]),
            (_, ["o"] | ["to_out", "0"]) => Some(&mut self.o),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let paths: &[&str] = match self.qkv {
            AttentionProjections::Fused(_) => &["qkv", "o"],
            AttentionProjections::Split(_) => &["to_q", "to_k", "to_v", "to_out.0"],
        };
        paths.iter().map(|path| (*path).to_owned()).collect()
    }
}

// The HF half-split RoPE that used to live here is now
// `mlx_gen::qkv::apply_rope(.., RopeStyle::RotateHalf, RotationAxes::HeadMajor, ..)` (SC-18319) —
// the identical `x·cos + rotate_half(x)·sin` expression over a full-width table.

// ── SwiGLU MLP ───────────────────────────────────────────────────────────────────────────
#[derive(Clone)]
pub struct Ideogram4Mlp(mlx_gen::mlp::SwiGluMlp);

impl Ideogram4Mlp {
    pub fn from_weights(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self(mlx_gen::mlp::SwiGluMlp::new(
            lin(w, &join(prefix, "w1"), false)?,
            lin(w, &join(prefix, "w3"), false)?,
            lin(w, &join(prefix, "w2"), false)?,
        )))
    }

    pub fn forward(&self, x: &Array) -> Result<Array> {
        self.0.forward(x)
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.0.quantize(bits, None)
    }
}

impl AdaptableHost for Ideogram4Mlp {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        let [gate, up, down] = self.0.projections_mut();
        match path {
            ["w1"] => Some(gate),
            ["w2"] => Some(down),
            ["w3"] => Some(up),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        ["w1", "w2", "w3"].into_iter().map(String::from).collect()
    }
}

// ── Block ────────────────────────────────────────────────────────────────────────────────
#[derive(Clone)]
pub struct Ideogram4Block {
    attention: Ideogram4Attention,
    feed_forward: Ideogram4Mlp,
    attention_norm1: Array,
    attention_norm2: Array,
    ffn_norm1: Array,
    ffn_norm2: Array,
    adaln_modulation: AdaptableLinear,
    eps: f32,
}

impl Ideogram4Block {
    pub fn from_weights(
        w: &Weights,
        prefix: &str,
        num_heads: i32,
        head_dim: i32,
        norm_eps: f32,
    ) -> Result<Self> {
        Self::from_layout(w, prefix, num_heads, head_dim, norm_eps, false)
    }

    pub(crate) fn from_layout(
        w: &Weights,
        prefix: &str,
        num_heads: i32,
        head_dim: i32,
        norm_eps: f32,
        diffusers: bool,
    ) -> Result<Self> {
        Ok(Self {
            attention: Ideogram4Attention::from_layout(
                w,
                &join(prefix, "attention"),
                num_heads,
                head_dim,
                diffusers,
            )?,
            feed_forward: Ideogram4Mlp::from_weights(w, &join(prefix, "feed_forward"))?,
            attention_norm1: w.require(&join(prefix, "attention_norm1.weight"))?.clone(),
            attention_norm2: w.require(&join(prefix, "attention_norm2.weight"))?.clone(),
            ffn_norm1: w.require(&join(prefix, "ffn_norm1.weight"))?.clone(),
            ffn_norm2: w.require(&join(prefix, "ffn_norm2.weight"))?.clone(),
            adaln_modulation: lin(w, &join(prefix, "adaln_modulation"), true)?,
            eps: norm_eps,
        })
    }

    /// `x`: `[B, L, hidden]`; `adaln_input`: `[B, 1, adaln_dim]`; `cos`/`sin`: `[B, L, head_dim]`;
    /// `mask`: optional additive `[B, 1, L, L]` (`None` = unmasked; see [`Ideogram4Attention::forward`]).
    pub fn forward(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
        adaln_input: &Array,
    ) -> Result<Array> {
        self.forward_with_attention(x, cos, sin, mask, adaln_input, AttentionPlan::UNBOUNDED)
    }

    /// As [`Self::forward`] with a bounded [`AttentionPlan`] routed through [`AttentionOp`]
    /// (OPT-10).
    pub fn forward_with_attention(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
        adaln_input: &Array,
        attention_plan: AttentionPlan<'_>,
    ) -> Result<Array> {
        self.forward_guided(x, cos, sin, mask, adaln_input, attention_plan, None)
    }

    /// As [`Self::forward_with_attention`] over packed prompt branches (SW-7519). Modulation and
    /// the MLP are per row, so only the attention needs the declaration.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        x: &Array,
        cos: &Array,
        sin: &Array,
        mask: Option<&Array>,
        adaln_input: &Array,
        attention_plan: AttentionPlan<'_>,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Array> {
        let mod_ = self.adaln_modulation.forward(adaln_input)?; // [B,1,4*hidden]
        let chunks = split(&mod_, 4, 2)?;
        let (scale_msa, gate_msa, scale_mlp, gate_mlp) =
            (&chunks[0], &chunks[1], &chunks[2], &chunks[3]);

        let normed = mlx_gen::nn::rms_norm_scale_modulate(
            x,
            Some(&self.attention_norm1),
            scale_msa,
            self.eps,
            false,
        )?;
        let attn_out =
            self.attention
                .forward_guided(&normed, cos, sin, mask, attention_plan, nag)?;
        let x = mlx_gen::nn::gated_tanh(
            x,
            gate_msa,
            &rms_norm(&attn_out, &self.attention_norm2, self.eps)?,
        )?;

        let normed2 = mlx_gen::nn::rms_norm_scale_modulate(
            &x,
            Some(&self.ffn_norm1),
            scale_mlp,
            self.eps,
            false,
        )?;
        let ff = self.feed_forward.forward(&normed2)?;
        let x = mlx_gen::nn::gated_tanh(&x, gate_mlp, &rms_norm(&ff, &self.ffn_norm2, self.eps)?)?;
        Ok(x)
    }

    pub fn is_quantized(&self) -> bool {
        self.attention.is_quantized() || self.adaln_modulation.is_quantized()
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.attention.quantize(bits)?;
        self.feed_forward.quantize(bits)?;
        self.adaln_modulation.quantize(bits, None)?;
        Ok(())
    }
}

impl AdaptableHost for Ideogram4Block {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        match path {
            ["attention", rest @ ..] => self.attention.adaptable_mut(rest),
            ["feed_forward", rest @ ..] => self.feed_forward.adaptable_mut(rest),
            ["adaln_modulation"] => Some(&mut self.adaln_modulation),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        let mut out = prefixed_paths("attention", &self.attention);
        out.extend(prefixed_paths("feed_forward", &self.feed_forward));
        out.push("adaln_modulation".to_string());
        out
    }
}
