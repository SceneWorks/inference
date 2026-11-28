//! Boogu DiT building blocks: GQA self-attention, the dual-stream joint attention, the SwiGLU FFN,
//! the `LuminaRMSNormZero` modulation, and the three block flavours (plain/context, modulated
//! single-stream, double-stream). Port of `mlx-gen-boogu`'s `transformer/block.rs`.
//!
//! All attention is **bidirectional** and, for the per-sample `B = 1` path, fully unmasked (every
//! token valid) — so SDPA takes no mask. Per-head q/k RMSNorm runs over the head dim before the
//! interleaved RoPE; GQA repeats each kv head to match the query heads.

use candle_gen::candle_core::{Result, Tensor, D};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::modulate::{adaln_scale_only, modulate, AdaLn};
use candle_gen::qkv::{
    self, AttnPrepSpec, NormDtype, QkNormSpec, QkvSource, RopeDtype, RopeSpec, RopeStyle,
    RopeTables, RotationAxes,
};

use crate::loader::{linear_detect, rmsnorm, Weights};
use crate::quant::QLinear;

/// diffusers `Attention(eps=1e-5)` — the per-head q/k RMSNorm epsilon.
const QK_EPS: f64 = 1e-5;

/// Join a module prefix with a leaf name.
fn join(prefix: &str, name: &str) -> String {
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

/// Bidirectional, unmasked scaled-dot-product attention. `q`/`k`/`v`: `[b, h, s, hd]` → `[b, h, s, hd]`.
/// Delegates to the shared i32-overflow-safe [`candle_gen::sdpa_budgeted_bhsd`] (sc-9570), which chunks
/// over the query rows once the full `[b,h,Sq,Sk]` scores tensor would exceed
/// [`candle_gen::ATTN_SCORES_BUDGET`] (the candle CUDA i32-index limit) — only the long Edit /
/// multi-reference joint sequences trip it. The `softmax_last_dim` closure keeps the exact fused softmax;
/// each query row's softmax is independent, so the chunked result is *mathematically* equal to the single
/// pass — not bitwise equal, since narrowing the query axis changes the GEMM `M` and so may change the
/// f32 accumulation order (SC-15943).
fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f64) -> Result<Tensor> {
    candle_gen::sdpa_budgeted_bhsd(
        q,
        k,
        v,
        scale,
        None,
        softmax_last_dim,
        candle_gen::ATTN_SCORES_BUDGET,
    ) // [b, h, s, hd]
}

// ── GQA self-attention (standard `BooguImageAttnProcessor`) ─────────────────────────────────
pub struct SelfAttention {
    q: QLinear,
    k: QLinear,
    v: QLinear,
    o: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl SelfAttention {
    pub fn load(
        w: &Weights,
        prefix: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        Ok(Self {
            q: linear_detect(w, &join(prefix, "to_q"), false)?,
            k: linear_detect(w, &join(prefix, "to_k"), false)?,
            v: linear_detect(w, &join(prefix, "to_v"), false)?,
            o: linear_detect(w, &join(prefix, "to_out.0"), false)?,
            norm_q: w.get(&join(prefix, "norm_q.weight"))?,
            norm_k: w.get(&join(prefix, "norm_k.weight"))?,
            heads,
            kv_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    /// `x`: `[b, s, hidden]`; `cos`/`sin`: `[1, s, head_dim/2]`. Unmasked (B=1 full sequence).
    pub fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let q = self.q.forward(x)?;
        let k = self.k.forward(x)?;
        let v = self.v.forward(x)?;
        let tables = RopeTables::new(cos, sin);
        let spec = AttnPrepSpec::new(self.heads, self.head_dim)
            .with_kv_heads(self.kv_heads)
            .with_qk_norm(
                QkNormSpec::per_head(&self.norm_q, &self.norm_k, QK_EPS)
                    .with_dtype(NormDtype::Native),
            )
            .with_rotation_axes(RotationAxes::TokenMajor)
            .with_rope(RopeSpec {
                style: RopeStyle::AdjacentPair,
                q: Some(tables),
                k: Some(tables),
                rot_dims: None,
                dtype: RopeDtype::RestoreInput,
            });
        let heads = qkv::prepare(
            QkvSource::Separate {
                q: &q,
                k: &k,
                v: &v,
            },
            &spec,
        )?;
        let o = sdpa(&heads.q, &heads.k, &heads.v, self.scale)?;
        let o = qkv::merge_heads(&o)?;
        self.o.forward(&o)
    }
}

// ── Dual-stream joint attention (`BooguImageDoubleStreamSelfAttnProcessor`) ──────────────────
/// Separate img/instruct QKV projections; the streams are concatenated **instruct-first**, attended
/// jointly, split back, projected by separate `img_out`/`instruct_out`, re-merged, and run through
/// the shared `to_out.0`.
pub struct JointAttention {
    img_q: QLinear,
    img_k: QLinear,
    img_v: QLinear,
    instruct_q: QLinear,
    instruct_k: QLinear,
    instruct_v: QLinear,
    img_out: QLinear,
    instruct_out: QLinear,
    to_out: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    heads: usize,
    kv_heads: usize,
    head_dim: usize,
    scale: f64,
}

impl JointAttention {
    pub fn load(
        w: &Weights,
        prefix: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
    ) -> Result<Self> {
        let p = |s: &str| join(prefix, s);
        Ok(Self {
            img_q: linear_detect(w, &p("processor.img_to_q"), false)?,
            img_k: linear_detect(w, &p("processor.img_to_k"), false)?,
            img_v: linear_detect(w, &p("processor.img_to_v"), false)?,
            instruct_q: linear_detect(w, &p("processor.instruct_to_q"), false)?,
            instruct_k: linear_detect(w, &p("processor.instruct_to_k"), false)?,
            instruct_v: linear_detect(w, &p("processor.instruct_to_v"), false)?,
            img_out: linear_detect(w, &p("processor.img_out"), false)?,
            instruct_out: linear_detect(w, &p("processor.instruct_out"), false)?,
            to_out: linear_detect(w, &p("to_out.0"), false)?,
            norm_q: w.get(&p("norm_q.weight"))?,
            norm_k: w.get(&p("norm_k.weight"))?,
            heads,
            kv_heads,
            head_dim,
            scale: (head_dim as f64).powf(-0.5),
        })
    }

    /// `img`: `[b, Li, D]`, `instruct`: `[b, Lt, D]`, joint `cos`/`sin`: `[1, Lt+Li, head_dim/2]`.
    /// Returns the joint attention output `[b, Lt+Li, D]` (instruct-first).
    pub fn forward(
        &self,
        img: &Tensor,
        instruct: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
    ) -> Result<Tensor> {
        let li = img.dim(1)?;
        let lt = instruct.dim(1)?;

        // Concatenate instruct-first along the sequence axis.
        let q = Tensor::cat(
            &[self.instruct_q.forward(instruct)?, self.img_q.forward(img)?],
            1,
        )?;
        let k = Tensor::cat(
            &[self.instruct_k.forward(instruct)?, self.img_k.forward(img)?],
            1,
        )?;
        let v = Tensor::cat(
            &[self.instruct_v.forward(instruct)?, self.img_v.forward(img)?],
            1,
        )?;

        let tables = RopeTables::new(cos, sin);
        let spec = AttnPrepSpec::new(self.heads, self.head_dim)
            .with_kv_heads(self.kv_heads)
            .with_qk_norm(
                QkNormSpec::per_head(&self.norm_q, &self.norm_k, QK_EPS)
                    .with_dtype(NormDtype::Native),
            )
            .with_rotation_axes(RotationAxes::TokenMajor)
            .with_rope(RopeSpec {
                style: RopeStyle::AdjacentPair,
                q: Some(tables),
                k: Some(tables),
                rot_dims: None,
                dtype: RopeDtype::RestoreInput,
            });
        let heads = qkv::prepare(
            QkvSource::Separate {
                q: &q,
                k: &k,
                v: &v,
            },
            &spec,
        )?;
        let o = sdpa(&heads.q, &heads.k, &heads.v, self.scale)?;
        let o = qkv::merge_heads(&o)?;

        // Split → separate output projections → re-merge → shared output projection. Contiguate the
        // `narrow`ed slices before the Linear matmuls.
        let instruct_part = o.narrow(1, 0, lt)?.contiguous()?;
        let img_part = o.narrow(1, lt, li)?.contiguous()?;
        let merged = Tensor::cat(
            &[
                self.instruct_out.forward(&instruct_part)?,
                self.img_out.forward(&img_part)?,
            ],
            1,
        )?;
        self.to_out.forward(&merged)
    }
}

// ── SwiGLU feed-forward (`LuminaFeedForward`) ───────────────────────────────────────────────
pub struct SwiGlu {
    w1: QLinear,
    w2: QLinear,
    w3: QLinear,
}

impl SwiGlu {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            w1: linear_detect(w, &join(prefix, "linear_1"), false)?,
            w2: linear_detect(w, &join(prefix, "linear_2"), false)?,
            w3: linear_detect(w, &join(prefix, "linear_3"), false)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = candle_gen::mlp::swiglu(&self.w1.forward(x)?, &self.w3.forward(x)?)?;
        self.w2.forward(&gated)
    }
}

/// `RMSNorm(x; weight) · (1 + scale)` — [`rmsnorm`] (candle's fused `ops::rms_norm`) then the
/// scale-only modulation, as the shared fused AdaLN (SW-6129, [`adaln_scale_only`] over
/// [`AdaLn::rms`]): one launch on CUDA, bit-identical to that chain, which it runs everywhere else.
pub(crate) fn rms_scale(x: &Tensor, weight: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    adaln_scale_only(x, &AdaLn::rms(eps).with_weight(weight), scale)
}

// ── LuminaRMSNormZero modulation ────────────────────────────────────────────────────────────
/// `emb = linear(silu(temb))` (`1024 → 4·D`), chunked into 4; the returned hidden is
/// `RMSNorm(x)·(1 + scale_msa)`. The caller reuses the other three chunks per its pattern.
pub struct ModNorm {
    linear: QLinear,
    norm: Tensor,
    eps: f64,
}

impl ModNorm {
    pub fn load(w: &Weights, prefix: &str, eps: f64) -> Result<Self> {
        Ok(Self {
            linear: linear_detect(w, &join(prefix, "linear"), true)?,
            norm: w.get(&join(prefix, "norm.weight"))?,
            eps,
        })
    }

    /// `x`: `[b, s, D]`, `temb`: `[b, 1, 1024]`. Returns `(normed, c1, c2, c3)` where `c1..c3` are
    /// chunks 1/2/3 (each `[b, 1, D]`) and `normed` is `[b, s, D]` = `RMSNorm(x)·(1 + chunk0)`.
    pub fn forward(&self, x: &Tensor, temb: &Tensor) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let emb = self.linear.forward(&temb.silu()?)?; // [b, 1, 4D]
        let chunks = emb.chunk(4, D::Minus1)?;
        let normed = rms_scale(x, &self.norm, self.eps, &chunks[0])?;
        Ok((
            normed,
            chunks[1].contiguous()?,
            chunks[2].contiguous()?,
            chunks[3].contiguous()?,
        ))
    }
}

// ── Plain (non-modulated) block — context refiner ───────────────────────────────────────────
pub struct PlainBlock {
    attn: SelfAttention,
    ff: SwiGlu,
    norm1: Tensor,
    norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    eps: f64,
}

impl PlainBlock {
    pub fn load(
        w: &Weights,
        prefix: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f64,
    ) -> Result<Self> {
        Ok(Self {
            attn: SelfAttention::load(w, &join(prefix, "attn"), heads, kv_heads, head_dim)?,
            ff: SwiGlu::load(w, &join(prefix, "feed_forward"))?,
            norm1: w.get(&join(prefix, "norm1.weight"))?,
            norm2: w.get(&join(prefix, "norm2.weight"))?,
            ffn_norm1: w.get(&join(prefix, "ffn_norm1.weight"))?,
            ffn_norm2: w.get(&join(prefix, "ffn_norm2.weight"))?,
            eps,
        })
    }

    pub fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let attn = self
            .attn
            .forward(&rmsnorm(x, &self.norm1, self.eps)?, cos, sin)?;
        let x = (x + rmsnorm(&attn, &self.norm2, self.eps)?)?;
        let mlp = self.ff.forward(&rmsnorm(&x, &self.ffn_norm1, self.eps)?)?;
        &x + rmsnorm(&mlp, &self.ffn_norm2, self.eps)?
    }
}

// ── Modulated single-stream / noise-refiner block ───────────────────────────────────────────
pub struct ModBlock {
    attn: SelfAttention,
    ff: SwiGlu,
    norm1: ModNorm,
    norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    eps: f64,
}

impl ModBlock {
    pub fn load(
        w: &Weights,
        prefix: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f64,
    ) -> Result<Self> {
        Ok(Self {
            attn: SelfAttention::load(w, &join(prefix, "attn"), heads, kv_heads, head_dim)?,
            ff: SwiGlu::load(w, &join(prefix, "feed_forward"))?,
            norm1: ModNorm::load(w, &join(prefix, "norm1"), eps)?,
            norm2: w.get(&join(prefix, "norm2.weight"))?,
            ffn_norm1: w.get(&join(prefix, "ffn_norm1.weight"))?,
            ffn_norm2: w.get(&join(prefix, "ffn_norm2.weight"))?,
            eps,
        })
    }

    /// `x`: `[b, s, D]`, `temb`: `[b, 1, 1024]`.
    pub fn forward(&self, x: &Tensor, cos: &Tensor, sin: &Tensor, temb: &Tensor) -> Result<Tensor> {
        let (normed, gate_msa, scale_mlp, gate_mlp) = self.norm1.forward(x, temb)?;
        let attn = self.attn.forward(&normed, cos, sin)?;
        let x = (x + gate_msa
            .tanh()?
            .broadcast_mul(&rmsnorm(&attn, &self.norm2, self.eps)?)?)?;
        let mlp_in = rms_scale(&x, &self.ffn_norm1, self.eps, &scale_mlp)?;
        let mlp = self.ff.forward(&mlp_in)?;
        &x + gate_mlp
            .tanh()?
            .broadcast_mul(&rmsnorm(&mlp, &self.ffn_norm2, self.eps)?)?
    }
}

// ── Double-stream block ─────────────────────────────────────────────────────────────────────
pub struct DoubleBlock {
    joint_attn: JointAttention,
    self_attn: SelfAttention,
    img_ff: SwiGlu,
    instruct_ff: SwiGlu,
    img_norm1: ModNorm,
    img_norm2: ModNorm,
    img_norm3: ModNorm,
    instruct_norm1: ModNorm,
    instruct_norm2: ModNorm,
    img_attn_norm: Tensor,
    img_self_attn_norm: Tensor,
    img_ffn_norm1: Tensor,
    img_ffn_norm2: Tensor,
    instruct_attn_norm: Tensor,
    instruct_ffn_norm1: Tensor,
    instruct_ffn_norm2: Tensor,
    eps: f64,
}

impl DoubleBlock {
    pub fn load(
        w: &Weights,
        prefix: &str,
        heads: usize,
        kv_heads: usize,
        head_dim: usize,
        eps: f64,
    ) -> Result<Self> {
        let req = |s: &str| w.get(&join(prefix, s));
        Ok(Self {
            joint_attn: JointAttention::load(
                w,
                &join(prefix, "img_instruct_attn"),
                heads,
                kv_heads,
                head_dim,
            )?,
            self_attn: SelfAttention::load(
                w,
                &join(prefix, "img_self_attn"),
                heads,
                kv_heads,
                head_dim,
            )?,
            img_ff: SwiGlu::load(w, &join(prefix, "img_feed_forward"))?,
            instruct_ff: SwiGlu::load(w, &join(prefix, "instruct_feed_forward"))?,
            img_norm1: ModNorm::load(w, &join(prefix, "img_norm1"), eps)?,
            img_norm2: ModNorm::load(w, &join(prefix, "img_norm2"), eps)?,
            img_norm3: ModNorm::load(w, &join(prefix, "img_norm3"), eps)?,
            instruct_norm1: ModNorm::load(w, &join(prefix, "instruct_norm1"), eps)?,
            instruct_norm2: ModNorm::load(w, &join(prefix, "instruct_norm2"), eps)?,
            img_attn_norm: req("img_attn_norm.weight")?,
            img_self_attn_norm: req("img_self_attn_norm.weight")?,
            img_ffn_norm1: req("img_ffn_norm1.weight")?,
            img_ffn_norm2: req("img_ffn_norm2.weight")?,
            instruct_attn_norm: req("instruct_attn_norm.weight")?,
            instruct_ffn_norm1: req("instruct_ffn_norm1.weight")?,
            instruct_ffn_norm2: req("instruct_ffn_norm2.weight")?,
            eps,
        })
    }

    /// `img`: `[b, Li, D]`, `instruct`: `[b, Lt, D]`; joint `cos`/`sin`: `[1, Lt+Li, head_dim/2]`;
    /// image `img_cos`/`img_sin`: `[1, Li, head_dim/2]`; `temb`: `[b, 1, 1024]`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        img: &Tensor,
        instruct: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        img_cos: &Tensor,
        img_sin: &Tensor,
        temb: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let lt = instruct.dim(1)?;
        let li = img.dim(1)?;

        let (img_n1, img_gate_msa, img_scale_mlp, img_gate_mlp) =
            self.img_norm1.forward(img, temb)?;
        let (img_n2, img_shift_mlp, _, _) = self.img_norm2.forward(img, temb)?;
        let (img_n3, img_gate_self, _, _) = self.img_norm3.forward(img, temb)?;
        let (ins_n1, ins_gate_msa, ins_scale_mlp, ins_gate_mlp) =
            self.instruct_norm1.forward(instruct, temb)?;
        let (ins_n2, ins_shift_mlp, _, _) = self.instruct_norm2.forward(instruct, temb)?;

        // Joint instruct↔img attention, then split back to the two streams.
        let joint = self.joint_attn.forward(&img_n1, &ins_n1, cos, sin)?;
        let instruct_attn_out = joint.narrow(1, 0, lt)?;
        let img_attn_out = joint.narrow(1, lt, li)?;

        // Image self-attention.
        let img_self_out = self.self_attn.forward(&img_n3, img_cos, img_sin)?;

        // Image residual updates.
        let img = (img
            + img_gate_msa.tanh()?.broadcast_mul(&rmsnorm(
                &img_attn_out,
                &self.img_attn_norm,
                self.eps,
            )?)?)?;
        let img = (&img
            + img_gate_self.tanh()?.broadcast_mul(&rmsnorm(
                &img_self_out,
                &self.img_self_attn_norm,
                self.eps,
            )?)?)?;
        let img_mlp_in = modulate(&img_n2, &img_scale_mlp, &img_shift_mlp)?;
        let img_mlp = self
            .img_ff
            .forward(&rmsnorm(&img_mlp_in, &self.img_ffn_norm1, self.eps)?)?;
        let img = (&img
            + img_gate_mlp.tanh()?.broadcast_mul(&rmsnorm(
                &img_mlp,
                &self.img_ffn_norm2,
                self.eps,
            )?)?)?;

        // Instruction residual updates.
        let instruct = (instruct
            + ins_gate_msa.tanh()?.broadcast_mul(&rmsnorm(
                &instruct_attn_out,
                &self.instruct_attn_norm,
                self.eps,
            )?)?)?;
        let ins_mlp_in = modulate(&ins_n2, &ins_scale_mlp, &ins_shift_mlp)?;
        let ins_mlp =
            self.instruct_ff
                .forward(&rmsnorm(&ins_mlp_in, &self.instruct_ffn_norm1, self.eps)?)?;
        let instruct = (&instruct
            + ins_gate_mlp.tanh()?.broadcast_mul(&rmsnorm(
                &ins_mlp,
                &self.instruct_ffn_norm2,
                self.eps,
            )?)?)?;

        Ok((img, instruct))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::Device;

    #[test]
    fn chunked_sdpa_matches_single_pass() {
        // Per-query-row softmax is independent, so chunking over query rows (forced via a tiny budget)
        // must match the single pass — the guard for the i32-overflow fix (sc-7523). Retargeted onto the
        // shared `candle_gen::sdpa_budgeted_bhsd` (sc-9570) with this crate's exact `softmax_last_dim`
        // closure and no mask.
        let dev = Device::Cpu;
        let (b, h, s, d) = (1usize, 2usize, 7usize, 4usize);
        let q = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let k = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let v = Tensor::randn(0f32, 1f32, (b, h, s, d), &dev).unwrap();
        let scale = (d as f64).powf(-0.5);
        let sm = |x: &Tensor| softmax_last_dim(x);
        // Huge budget → single pass; tiny budget (1) → single-row chunks; a MID-SIZE budget forces
        // multi-row chunks + a remainder (block=3 over s=7 → 3,3,1) — the sc-9116 hardening ask.
        let single =
            candle_gen::sdpa_budgeted_bhsd_materialized(&q, &k, &v, scale, None, sm, usize::MAX)
                .unwrap();
        let a = single.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // budget = b·h·s·block = 1·2·7·3 = 42 → block = 42/(1·2·7) = 3.
        for budget in [1usize, 42] {
            let chunked =
                candle_gen::sdpa_budgeted_bhsd_materialized(&q, &k, &v, scale, None, sm, budget)
                    .unwrap();
            assert_eq!(single.dims(), chunked.dims());
            let c = chunked.flatten_all().unwrap().to_vec1::<f32>().unwrap();
            for (x, y) in a.iter().zip(&c) {
                assert!(
                    (x - y).abs() < 1e-6,
                    "chunked sdpa diverged at budget {budget}: {x} vs {y}"
                );
            }
        }
    }
}

/// SW-6129: the LuminaRMSNormZero / FFN scale-only sites are the shared fused AdaLN.
#[cfg(test)]
pub(crate) mod adaln_route_tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};

    fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
        let mut s = seed | 1;
        let v: Vec<f32> = (0..dims.iter().product::<usize>())
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                ((s >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32 * amp + bias
            })
            .collect();
        Tensor::from_vec(v, dims, dev).unwrap()
    }

    pub(crate) fn bits(t: &Tensor) -> Vec<u32> {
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

    /// Boogu width (3360): `x [1, 40, D]`, a `[1, 1, 4·D]` ModNorm table (chunk views), a weight.
    fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let d = 3360;
        let x = values(&[1, 40, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let emb = values(&[1, 1, 4 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        let w = values(&[d], 3, 0.4, 1.0, dev).to_dtype(dtype).unwrap();
        (x, emb, w)
    }

    /// `rms_scale` equals both former forms: ModNorm's `rmsnorm · (chunk.contiguous() + 1)` and
    /// the FFN's `rmsnorm · (scale + 1)`.
    #[test]
    fn fused_scale_only_site_matches_the_former_chain() {
        let eps = 1e-5;
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, emb, w) = operands(dtype, &Device::Cpu);
            let chunks = emb.chunk(4, D::Minus1).unwrap();
            let got = rms_scale(&x, &w, eps, &chunks[0]).unwrap();
            let scale = (chunks[0].contiguous().unwrap() + 1.0).unwrap();
            let want = rmsnorm(&x, &w, eps).unwrap().broadcast_mul(&scale).unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// CUDA bf16: the scale-only site takes the fused AdaLN and is bit-identical to the same call
    /// with the kernel switch off.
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
        let (x, emb, w) = operands(DType::BF16, &dev);
        let chunks = emb.chunk(4, D::Minus1).unwrap();
        let run = || {
            let a = rms_scale(&x, &w, 1e-5, &chunks[0]).unwrap();
            let b = crate::transformer::norm_out_scale(&x, &chunks[1]).unwrap();
            Tensor::cat(&[a, b], 0).unwrap()
        };
        ADALN_PATH.set_enabled(Some(true));
        let start = ADALN_PATH.thread_counts();
        let on = run();
        let c_on = ADALN_PATH.thread_counts().since(&start);
        assert_eq!((c_on.fused, c_on.reference_total()), (CALLS, 0), "{c_on}");
        ADALN_PATH.set_enabled(Some(false));
        let start = ADALN_PATH.thread_counts();
        let off = run();
        let c_off = ADALN_PATH.thread_counts().since(&start);
        assert_eq!(c_off.reference_for("disabled"), CALLS, "{c_off}");
        ADALN_PATH.set_enabled(Some(true));
        let (a, b) = (bits(&on), bits(&off));
        let mismatches = a.iter().zip(&b).filter(|(p, q)| p != q).count();
        println!(
            "boogu adaln (bf16, D=3360): {mismatches} of {} differ; on {c_on}, off {c_off}",
            a.len()
        );
        assert_eq!(mismatches, 0);
    }
}
