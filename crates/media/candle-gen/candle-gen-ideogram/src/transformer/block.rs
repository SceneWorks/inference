//! Ideogram 4 DiT block: attention + SwiGLU MLP with AdaLN "sandwich" norms (a pre-norm scaled by
//! `1+scale`, a post-norm gated by `tanh(gate)`), full segment-masked attention, per-head q/k
//! RMSNorm, and interleaved 3D MRoPE. Port of `Ideogram4Attention` / `Ideogram4MLP` /
//! `Ideogram4TransformerBlock`.

use candle_gen::attention::{attend_nag, AttnInputs, AttnMask, AttnPolicy};
use candle_gen::candle_core::{Result, Tensor, D};
use candle_gen::candle_nn::ops::softmax_last_dim;
use candle_gen::gen_core::attention_budget::AttentionPlan;
use candle_gen::gen_core::nag::AttnNag;

use super::rmsnorm;
use candle_gen::modulate::{adaln_scale_only, AdaLn};
#[cfg(test)]
use candle_gen::rope::{RopeLayout, RopeMath, RopeSpec};

/// Ideogram's DiT RoPE: HF half-split pairs on `[B, H, L, hd]`, per-batch full-width `[B, L, hd]`
/// MRoPE tables, rotated in the activation dtype (the tables cast down).
#[cfg(test)]
pub(crate) const IDEOGRAM_ROPE: RopeSpec =
    RopeSpec::split_half(RopeLayout::Bhsd).with_math(RopeMath::Native);
use crate::loader::{linear_detect, Weights};
use crate::quant::QLinear;

/// Per-head q/k RMSNorm eps (upstream `Ideogram4Attention`, hardcoded 1e-5).
const ATTN_QK_EPS: f64 = 1e-5;

// ── Attention ────────────────────────────────────────────────────────────────────────────
enum AttentionProjections {
    Fused(QLinear),
    Split {
        q: Box<QLinear>,
        k: Box<QLinear>,
        v: Box<QLinear>,
    },
}

pub struct Ideogram4Attention {
    qkv: AttentionProjections,
    o: QLinear,
    norm_q: Tensor,
    norm_k: Tensor,
    num_heads: usize,
    head_dim: usize,
}

impl Ideogram4Attention {
    pub fn load(w: &Weights, prefix: &str, num_heads: usize, head_dim: usize) -> Result<Self> {
        let split = w.contains(&format!("{prefix}.to_q.weight"));
        let (qkv, out_key) = if split {
            (
                AttentionProjections::Split {
                    q: Box::new(linear_detect(w, &format!("{prefix}.to_q"), false)?),
                    k: Box::new(linear_detect(w, &format!("{prefix}.to_k"), false)?),
                    v: Box::new(linear_detect(w, &format!("{prefix}.to_v"), false)?),
                },
                "to_out.0",
            )
        } else {
            (
                AttentionProjections::Fused(linear_detect(w, &format!("{prefix}.qkv"), false)?),
                "o",
            )
        };
        Ok(Self {
            qkv,
            o: linear_detect(w, &format!("{prefix}.{out_key}"), false)?,
            norm_q: w.get(&format!("{prefix}.norm_q.weight"))?,
            norm_k: w.get(&format!("{prefix}.norm_k.weight"))?,
            num_heads,
            head_dim,
        })
    }

    /// `x`: `[B, L, emb]`; `cos`/`sin`: `[B, L, head_dim]`; `mask`: optional additive `[B, 1, L, L]`
    /// (`None` skips the add — uniform-segment path, sc-8992).
    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        attention_budget: usize,
    ) -> Result<Tensor> {
        self.forward_guided(x, cos, sin, mask, attention_budget, None)
    }

    /// [`forward`](Self::forward) over packed prompt branches (SW-7519): with `nag` the shared op
    /// attends each branch over its own rows. The segment `mask` spans the packed rows, so the op
    /// applies it to both branches.
    pub(crate) fn forward_guided(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        attention_budget: usize,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Tensor> {
        let tables = candle_gen::qkv::RopeTables::new(cos, sin);
        let spec = candle_gen::qkv::AttnPrepSpec::new(self.num_heads, self.head_dim)
            .with_qk_norm(
                candle_gen::qkv::QkNormSpec::per_head(&self.norm_q, &self.norm_k, ATTN_QK_EPS)
                    .with_dtype(candle_gen::qkv::NormDtype::Native),
            )
            .with_rotation_axes(candle_gen::qkv::RotationAxes::HeadMajor)
            .with_rope(candle_gen::qkv::RopeSpec {
                style: candle_gen::qkv::RopeStyle::RotateHalf,
                q: Some(tables),
                k: Some(tables),
                rot_dims: None,
                dtype: candle_gen::qkv::RopeDtype::Stream,
            });
        use candle_gen::qkv::{prepare, QkvSource};
        let heads = match &self.qkv {
            AttentionProjections::Fused(qkv) => {
                prepare(QkvSource::Packed(&qkv.forward(x)?), &spec)?
            }
            AttentionProjections::Split { q, k, v } => prepare(
                QkvSource::Separate {
                    q: &q.forward(x)?,
                    k: &k.forward(x)?,
                    v: &v.forward(x)?,
                },
                &spec,
            )?,
        };

        let scale = (self.head_dim as f64).powf(-0.5);
        // Uniform-segment renders pass `None` (mask is all-zeros): skip the broadcast-add entirely
        // (sc-8992). `softmax(scores + 0) == softmax(scores)`, so this is byte-identical. The additive
        // mask is `[B,1,L,L]` (per-query) — cast to the scores dtype up front so the budgeted helper's
        // per-chunk narrow over dim-2 slices the matching query rows.
        // i32-overflow guard (sc-9116): the image-token scores `[B,H,L,L]` reach `~24·16384² ≈ 6.4e9 >
        // i32::MAX` at a 2048² render, so chunk over the query rows (byte-identical for common sizes).
        let mask = mask.map(|m| m.to_dtype(heads.q.dtype())).transpose()?;
        let o = match nag {
            // NAG (SW-7519): the shared op attends each prompt branch over its own rows.
            Some(nag) => {
                let inputs = AttnInputs::new(&heads.q, &heads.k, &heads.v).with_nag(nag);
                let inputs = match mask.as_ref() {
                    Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                    None => inputs,
                };
                attend_nag(
                    "ideogram",
                    inputs,
                    // The default `head_dim^-0.5` score scale is Ideogram's `scale`.
                    AttnPolicy::dense().with_plan(AttentionPlan::budgeted(
                        candle_gen::attention::attention_budget_from_usize(attention_budget),
                    )),
                )
                .map_err(into_candle_core)?
            }
            None => candle_gen::sdpa_budgeted_bhsd(
                &heads.q,
                &heads.k,
                &heads.v,
                scale,
                mask.as_ref(),
                softmax_last_dim,
                attention_budget,
            )?,
        }; // [B,H,L,hd]
        let o = candle_gen::qkv::merge_heads(&o)?;
        self.o.forward(&o)
    }

    /// Visit the two adaptable attention projections (`{prefix}.qkv`, `{prefix}.o`) with their canonical
    /// DiT dotted paths — the surface the TurboTime LoRA's `qkv`/`o` targets resolve against (sc-11104).
    pub fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        match &mut self.qkv {
            AttentionProjections::Fused(qkv) => {
                f(&format!("{prefix}.qkv"), qkv)?;
                f(&format!("{prefix}.o"), &mut self.o)
            }
            AttentionProjections::Split { q, k, v } => {
                f(&format!("{prefix}.to_q"), q)?;
                f(&format!("{prefix}.to_k"), k)?;
                f(&format!("{prefix}.to_v"), v)?;
                f(&format!("{prefix}.to_out.0"), &mut self.o)
            }
        }
    }
}

/// HF half-split RoPE in `[B, H, L, hd]` layout: `cos`/`sin` `[B, L, hd]` → broadcast over heads.
///
/// SW-6129: the shared [`candle_gen::rope::apply_rope`] with [`IDEOGRAM_ROPE`] — fused on CUDA, and
/// elsewhere the shared reference chain, op for op this function's former body (`rope_route_tests`).
#[cfg(test)]
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    candle_gen::rope::apply_rope(x, cos, sin, &IDEOGRAM_ROPE)
}

// ── SwiGLU MLP ───────────────────────────────────────────────────────────────────────────
pub struct Ideogram4Mlp {
    w1: QLinear,
    w2: QLinear,
    w3: QLinear,
}

impl Ideogram4Mlp {
    pub fn load(w: &Weights, prefix: &str) -> Result<Self> {
        Ok(Self {
            w1: linear_detect(w, &format!("{prefix}.w1"), false)?,
            w2: linear_detect(w, &format!("{prefix}.w2"), false)?,
            w3: linear_detect(w, &format!("{prefix}.w3"), false)?,
        })
    }

    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let gated = candle_gen::mlp::swiglu(&self.w1.forward(x)?, &self.w3.forward(x)?)?;
        self.w2.forward(&gated)
    }

    /// Visit the three adaptable SwiGLU projections (`{prefix}.w1/w2/w3`) with their canonical DiT
    /// dotted paths — the surface the TurboTime LoRA's feed-forward targets resolve against (sc-11104).
    pub fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        f(&format!("{prefix}.w1"), &mut self.w1)?;
        f(&format!("{prefix}.w2"), &mut self.w2)?;
        f(&format!("{prefix}.w3"), &mut self.w3)?;
        Ok(())
    }
}

// ── Block ────────────────────────────────────────────────────────────────────────────────
pub struct Ideogram4Block {
    attention: Ideogram4Attention,
    feed_forward: Ideogram4Mlp,
    attention_norm1: Tensor,
    attention_norm2: Tensor,
    ffn_norm1: Tensor,
    ffn_norm2: Tensor,
    adaln_modulation: QLinear,
    eps: f64,
}

impl Ideogram4Block {
    pub fn load(
        w: &Weights,
        prefix: &str,
        num_heads: usize,
        head_dim: usize,
        norm_eps: f64,
    ) -> Result<Self> {
        Ok(Self {
            attention: Ideogram4Attention::load(
                w,
                &format!("{prefix}.attention"),
                num_heads,
                head_dim,
            )?,
            feed_forward: Ideogram4Mlp::load(w, &format!("{prefix}.feed_forward"))?,
            attention_norm1: w.get(&format!("{prefix}.attention_norm1.weight"))?,
            attention_norm2: w.get(&format!("{prefix}.attention_norm2.weight"))?,
            ffn_norm1: w.get(&format!("{prefix}.ffn_norm1.weight"))?,
            ffn_norm2: w.get(&format!("{prefix}.ffn_norm2.weight"))?,
            adaln_modulation: linear_detect(w, &format!("{prefix}.adaln_modulation"), true)?,
            eps: norm_eps,
        })
    }

    /// `x`: `[B, L, emb]`; `adaln_input`: `[B, 1, adaln_dim]`; `cos`/`sin`: `[B, L, head_dim]`;
    /// `mask`: optional additive `[B, 1, L, L]` (`None` = uniform segment, no masking; sc-8992).
    pub fn forward(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        adaln_input: &Tensor,
        attention_budget: usize,
    ) -> Result<Tensor> {
        self.forward_guided(x, cos, sin, mask, adaln_input, attention_budget, None)
    }

    /// [`forward`](Self::forward) over packed prompt branches (SW-7519). Modulation and the MLP
    /// are per row, so only the attention needs the declaration.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        mask: Option<&Tensor>,
        adaln_input: &Tensor,
        attention_budget: usize,
        nag: Option<AttnNag<'_>>,
    ) -> Result<Tensor> {
        let mod_ = self.adaln_modulation.forward(adaln_input)?; // [B,1,4*emb]
        let chunks = mod_.chunk(4, D::Minus1)?;
        let gate_msa = chunks[1].contiguous()?.tanh()?;
        let gate_mlp = chunks[3].contiguous()?.tanh()?;

        let normed = rms_scale(x, &self.attention_norm1, self.eps, &chunks[0])?;
        let attn_out =
            self.attention
                .forward_guided(&normed, cos, sin, mask, attention_budget, nag)?;
        let x =
            (x + rmsnorm(&attn_out, &self.attention_norm2, self.eps)?.broadcast_mul(&gate_msa)?)?;

        let normed2 = rms_scale(&x, &self.ffn_norm1, self.eps, &chunks[2])?;
        let ff = self.feed_forward.forward(&normed2)?;
        let x = (&x + rmsnorm(&ff, &self.ffn_norm2, self.eps)?.broadcast_mul(&gate_mlp)?)?;
        Ok(x)
    }

    /// Visit every adaptable projection in this block with its canonical DiT dotted path (sc-11104):
    /// `{prefix}.attention.{qkv,o}`, `{prefix}.feed_forward.{w1,w2,w3}`, `{prefix}.adaln_modulation`.
    pub fn visit_adaptable_mut(
        &mut self,
        prefix: &str,
        f: &mut dyn FnMut(&str, &mut QLinear) -> Result<()>,
    ) -> Result<()> {
        self.attention
            .visit_adaptable_mut(&format!("{prefix}.attention"), f)?;
        self.feed_forward
            .visit_adaptable_mut(&format!("{prefix}.feed_forward"), f)?;
        f(
            &format!("{prefix}.adaln_modulation"),
            &mut self.adaln_modulation,
        )?;
        Ok(())
    }
}

/// The shared op's error as the block's `candle_core` error.
fn into_candle_core(error: candle_gen::CandleError) -> candle_gen::candle_core::Error {
    match error {
        candle_gen::CandleError::Candle(error) => error,
        other => candle_gen::candle_core::Error::Msg(other.to_string()),
    }
}

/// `RMSNorm(x; weight) · (1 + scale)` — [`rmsnorm`] (candle's fused `ops::rms_norm`) then the
/// block's scale-only modulation (`chunk + 1`, then `broadcast_mul`), as the shared fused AdaLN
/// (SW-6129, [`adaln_scale_only`] over [`AdaLn::rms`]): one launch on CUDA, bit-identical to that
/// chain, which it runs everywhere else.
pub(crate) fn rms_scale(x: &Tensor, weight: &Tensor, eps: f64, scale: &Tensor) -> Result<Tensor> {
    adaln_scale_only(x, &AdaLn::rms(eps).with_weight(weight), scale)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_gen::candle_core::{safetensors, DType, Device};
    use std::collections::HashMap;
    use std::path::Path;

    /// Build a `Weights` over a written dense component from `(name → [out,in]-or-[dim])` shapes.
    fn weights_from(dir: &Path, shapes: &[(&str, Vec<usize>)]) -> Weights {
        let dev = Device::Cpu;
        let mut map: HashMap<String, Tensor> = HashMap::new();
        for (name, dims) in shapes {
            map.insert(
                (*name).to_string(),
                Tensor::randn(0f32, 1f32, dims.clone(), &dev).unwrap(),
            );
        }
        std::fs::create_dir_all(dir).unwrap();
        safetensors::save(&map, dir.join("model.safetensors")).unwrap();
        Weights::from_dir(dir, &dev, DType::F32).unwrap()
    }

    /// **The block visitor emits the canonical DiT dotted paths (sc-11104).** These are exactly the keys
    /// the TurboTime LoRA's prefix-stripped modules resolve against, so a path typo here would silently
    /// drop every residual (no-match). Locks the full per-block surface, in walk order.
    #[test]
    fn block_visitor_emits_canonical_paths() {
        let (e, h, hd, hidden) = (8usize, 2usize, 4usize, 16usize);
        let dir_tmp = tempfile::tempdir().unwrap();
        let dir = dir_tmp.path().to_path_buf();
        let w = weights_from(
            &dir,
            &[
                ("layers.0.attention.qkv.weight", vec![3 * h * hd, e]),
                ("layers.0.attention.o.weight", vec![e, h * hd]),
                ("layers.0.attention.norm_q.weight", vec![hd]),
                ("layers.0.attention.norm_k.weight", vec![hd]),
                ("layers.0.feed_forward.w1.weight", vec![hidden, e]),
                ("layers.0.feed_forward.w2.weight", vec![e, hidden]),
                ("layers.0.feed_forward.w3.weight", vec![hidden, e]),
                ("layers.0.adaln_modulation.weight", vec![4 * e, e]),
                ("layers.0.adaln_modulation.bias", vec![4 * e]),
                ("layers.0.attention_norm1.weight", vec![e]),
                ("layers.0.attention_norm2.weight", vec![e]),
                ("layers.0.ffn_norm1.weight", vec![e]),
                ("layers.0.ffn_norm2.weight", vec![e]),
            ],
        );
        let mut block = Ideogram4Block::load(&w, "layers.0", h, hd, 1e-6).unwrap();
        let mut paths = Vec::new();
        block
            .visit_adaptable_mut("layers.0", &mut |p, _| {
                paths.push(p.to_string());
                Ok(())
            })
            .unwrap();
        assert_eq!(
            paths,
            vec![
                "layers.0.attention.qkv",
                "layers.0.attention.o",
                "layers.0.feed_forward.w1",
                "layers.0.feed_forward.w2",
                "layers.0.feed_forward.w3",
                "layers.0.adaln_modulation",
            ]
        );
    }
}

#[cfg(test)]
mod rope_route_tests {
    use super::*;
    use crate::transformer::mrope::Ideogram4MRoPE;
    use candle_gen::candle_core::{DType, Device};

    /// The pre-SW-6129 `apply_rope`, verbatim (the oracle).
    fn former(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
        let cos = cos.unsqueeze(1)?.to_dtype(x.dtype())?; // [B,1,L,hd]
        let sin = sin.unsqueeze(1)?.to_dtype(x.dtype())?;
        let chunks = x.chunk(2, D::Minus1)?;
        let x1 = chunks[0].contiguous()?;
        let x2 = chunks[1].contiguous()?;
        let rot = Tensor::cat(&[&x2.neg()?, &x1], D::Minus1)?;
        x.broadcast_mul(&cos)? + rot.broadcast_mul(&sin)?
    }

    fn bits(t: &Tensor) -> Vec<u32> {
        let v = t.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        v.to_vec1::<f32>()
            .unwrap()
            .into_iter()
            .map(f32::to_bits)
            .collect()
    }

    /// Real per-batch MRoPE tables for `b` rows of `l` grid tokens (t, h, w ids differ per batch).
    fn tables(b: usize, l: usize, hd: usize, dev: &Device) -> (Tensor, Tensor) {
        let rope = Ideogram4MRoPE::new(hd, 10000.0, [24, 20, 20], dev).unwrap();
        let ids: Vec<f32> = (0..b * l)
            .flat_map(|i| {
                let (bi, li) = (i / l, i % l);
                [(bi + 1) as f32, (li / 8) as f32, (li % 8 + bi) as f32]
            })
            .collect();
        let pos = Tensor::from_vec(ids, (b, l, 3), dev).unwrap();
        rope.forward(&pos).unwrap()
    }

    /// SW-6129: the shared route is bit-identical to the former private chain on CPU, f32 / bf16 /
    /// f16, per-batch tables.
    #[test]
    fn shared_rope_matches_the_former_private_chain() {
        let dev = Device::Cpu;
        let (b, h, l, hd) = (2, 3, 24, 128);
        let (cos, sin) = tables(b, l, hd, &dev);
        let x32 = Tensor::randn(0f32, 1.0, (b, h, l, hd), &dev).unwrap();
        for dt in [DType::F32, DType::BF16, DType::F16] {
            let x = x32.to_dtype(dt).unwrap();
            let got = apply_rope(&x, &cos, &sin).unwrap();
            assert_eq!((got.dims(), got.dtype()), (x.dims(), dt));
            assert_eq!(bits(&got), bits(&former(&x, &cos, &sin).unwrap()), "{dt:?}");
        }
    }

    /// CUDA bf16 smoke: the Ideogram RoPE route takes the fused kernel, bit-identical to the shared
    /// reference (switch off) and the former private chain.
    #[cfg(feature = "cuda")]
    #[test]
    #[ignore = "CUDA compute: run by the validation workflow, not CI"]
    fn cuda_bf16_rope_route_is_fused_and_bit_identical() {
        use candle_gen::fused_path::media_fused_policy_guard;
        use candle_gen::rope::ROPE_PATH;
        let dev = Device::new_cuda(0).unwrap();
        let _media = media_fused_policy_guard(Some(true));
        let _rope = ROPE_PATH.guard(Some(true));
        // CFG batch of 2 over a 1024^2 grid (4096 tokens) + 256 text, 24 heads x 128.
        let (b, h, l, hd) = (2, 24, 4096 + 256, 128);
        let (cos, sin) = tables(b, l, hd, &dev);
        let x = Tensor::randn(0f32, 1.0, (b, h, l, hd), &dev).unwrap();
        let x = x.to_dtype(DType::BF16).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        let start = ROPE_PATH.thread_counts();
        let on = apply_rope(&x, &cos, &sin).unwrap();
        let c = ROPE_PATH.thread_counts().since(&start);
        assert_eq!((c.fused, c.reference_total()), (1, 0), "{c}");
        ROPE_PATH.set_enabled(Some(false));
        let off = apply_rope(&x, &cos, &sin).unwrap();
        ROPE_PATH.set_enabled(Some(true));
        assert_eq!(bits(&on), bits(&off));
        assert_eq!(bits(&on), bits(&former(&x, &cos, &sin).unwrap()));
    }
}

/// SW-6129: the block scale-only sites and the final layer are the shared fused AdaLN.
#[cfg(test)]
pub(crate) mod adaln_route_tests {
    use super::*;
    use candle_gen::candle_core::{DType, Device};

    pub(crate) fn values(dims: &[usize], seed: u64, amp: f32, bias: f32, dev: &Device) -> Tensor {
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

    /// Ideogram-4 width (3072): `x [2, 40, D]`, a `[2, 1, 4·D]` adaLN table (chunk views), a weight.
    pub(crate) fn operands(dtype: DType, dev: &Device) -> (Tensor, Tensor, Tensor) {
        let d = 3072;
        let x = values(&[2, 40, d], 1, 3.0, 0.3, dev)
            .to_dtype(dtype)
            .unwrap();
        let m = values(&[2, 1, 4 * d], 2, 0.5, 0.0, dev)
            .to_dtype(dtype)
            .unwrap();
        let w = values(&[d], 3, 0.4, 1.0, dev).to_dtype(dtype).unwrap();
        (x, m, w)
    }

    /// `rms_scale` equals the former `rmsnorm(x) · (chunk.contiguous() + 1)`.
    #[test]
    fn fused_scale_only_site_matches_the_former_chain() {
        for dtype in [DType::F32, DType::BF16, DType::F16] {
            let (x, m, w) = operands(dtype, &Device::Cpu);
            let chunks = m.chunk(4, D::Minus1).unwrap();
            let got = rms_scale(&x, &w, 1e-5, &chunks[2]).unwrap();
            let scale = (chunks[2].contiguous().unwrap() + 1.0).unwrap();
            let want = rmsnorm(&x, &w, 1e-5)
                .unwrap()
                .broadcast_mul(&scale)
                .unwrap();
            assert_eq!(bits(&got), bits(&want), "{dtype:?}");
        }
    }

    /// CUDA bf16: the block site and the final-layer site take the fused AdaLN and are
    /// bit-identical to the same calls with the kernel switch off.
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
        let (x, m, w) = operands(DType::BF16, &dev);
        let chunks = m.chunk(4, D::Minus1).unwrap();
        let run = || {
            let a = rms_scale(&x, &w, 1e-5, &chunks[0]).unwrap();
            let b = super::super::model::final_norm_scale(&x, &chunks[1]).unwrap();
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
            "ideogram adaln (bf16, D=3072): {mismatches} of {} differ; on {c_on}, off {c_off}",
            a.len()
        );
        assert_eq!(mismatches, 0);
    }
}
