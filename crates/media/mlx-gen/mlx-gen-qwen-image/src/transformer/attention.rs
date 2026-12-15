//! Joint (dual-stream) attention. Port of the fork's `QwenAttention`: separate q/k/v projections
//! for the image (`to_*`) and text (`add_*_proj`) streams, per-head q/k RMSNorm, **interleaved**
//! complex RoPE, then attention over the concatenated `[txt, img]` sequence, split back into the
//! two streams and projected (`attn_to_out.0` / `to_add_out`). All eight projections are
//! [`AdaptableLinear`] (Q8-quantizable); the q/k RMSNorm weights stay dense.

use mlx_rs::fast::rms_norm;
use mlx_rs::ops::indexing::IndexOp;
use mlx_rs::ops::{concatenate_axis, split_sections};
use mlx_rs::Array;

use mlx_gen::adapters::{AdaptableHost, AdaptableLinear};
use mlx_gen::attention::{
    sdpa_budgeted_bhsd, AttentionChunkAxis, AttentionOp, AttentionPlan, AttnInputs, AttnMask,
    AttnPerturbation, AttnPolicy, AttnScale,
};
use mlx_gen::gen_core::attention::PagSpan;
use mlx_gen::gen_core::nag::{AttnNag, NagLayout, NagSpan};
use mlx_gen::weights::Weights;
use mlx_gen::{Error, Result};

use super::{join, linear_from};

const RMS_EPS: f32 = 1e-6;

pub struct QwenJointAttention {
    to_q: AdaptableLinear,
    to_k: AdaptableLinear,
    to_v: AdaptableLinear,
    add_q: AdaptableLinear,
    add_k: AdaptableLinear,
    add_v: AdaptableLinear,
    to_out: AdaptableLinear,
    to_add_out: AdaptableLinear,
    norm_q: Array,
    norm_k: Array,
    norm_added_q: Array,
    norm_added_k: Array,
    num_heads: i32,
    head_dim: i32,
    scale: f32,
}

impl AdaptableHost for QwenJointAttention {
    fn adaptable_mut(&mut self, path: &[&str]) -> Option<&mut AdaptableLinear> {
        // Trained-file (diffusers) naming → fields: image stream `to_q/k/v` + `to_out.0`; text
        // stream `add_{q,k,v}_proj` → `add_{q,k,v}` and `to_add_out`.
        match path {
            ["to_q"] => Some(&mut self.to_q),
            ["to_k"] => Some(&mut self.to_k),
            ["to_v"] => Some(&mut self.to_v),
            ["to_out", "0"] => Some(&mut self.to_out),
            ["add_q_proj"] => Some(&mut self.add_q),
            ["add_k_proj"] => Some(&mut self.add_k),
            ["add_v_proj"] => Some(&mut self.add_v),
            ["to_add_out"] => Some(&mut self.to_add_out),
            _ => None,
        }
    }

    fn adaptable_paths(&self) -> Vec<String> {
        [
            "to_q",
            "to_k",
            "to_v",
            "to_out.0",
            "add_q_proj",
            "add_k_proj",
            "add_v_proj",
            "to_add_out",
        ]
        .into_iter()
        .map(String::from)
        .collect()
    }
}

impl QwenJointAttention {
    pub fn from_weights(w: &Weights, prefix: &str, num_heads: i32, head_dim: i32) -> Result<Self> {
        let g = |s: &str| w.require(&join(prefix, s)).cloned();
        Ok(Self {
            to_q: linear_from(w, &join(prefix, "to_q"), true)?,
            to_k: linear_from(w, &join(prefix, "to_k"), true)?,
            to_v: linear_from(w, &join(prefix, "to_v"), true)?,
            add_q: linear_from(w, &join(prefix, "add_q_proj"), true)?,
            add_k: linear_from(w, &join(prefix, "add_k_proj"), true)?,
            add_v: linear_from(w, &join(prefix, "add_v_proj"), true)?,
            to_out: linear_from(w, &join(prefix, "attn_to_out.0"), true)?,
            to_add_out: linear_from(w, &join(prefix, "to_add_out"), true)?,
            norm_q: g("norm_q.weight")?,
            norm_k: g("norm_k.weight")?,
            norm_added_q: g("norm_added_q.weight")?,
            norm_added_k: g("norm_added_k.weight")?,
            num_heads,
            head_dim,
            scale: (head_dim as f32).powf(-0.5),
        })
    }

    pub fn quantize(&mut self, bits: i32) -> Result<()> {
        self.to_q.quantize(bits, None)?;
        self.to_k.quantize(bits, None)?;
        self.to_v.quantize(bits, None)?;
        self.add_q.quantize(bits, None)?;
        self.add_k.quantize(bits, None)?;
        self.add_v.quantize(bits, None)?;
        self.to_out.quantize(bits, None)?;
        self.to_add_out.quantize(bits, None)?;
        Ok(())
    }

    /// `img`/`txt`: `[B, seq, dim]`; rope tables `[seq, head_dim/2]`; `mask`: optional additive
    /// `[B, 1, 1, txt+img]`. Returns `(img_attn, txt_attn)`.
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        img: &Array,
        txt: &Array,
        img_cos: &Array,
        img_sin: &Array,
        txt_cos: &Array,
        txt_sin: &Array,
        mask: Option<&Array>,
    ) -> Result<(Array, Array)> {
        self.forward_budgeted(
            img,
            txt,
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            mask,
            AttentionPlan::UNBOUNDED,
        )
    }

    /// Joint attention with the shared request-scoped rung-3 query budget.
    ///
    /// The unbounded plan is the historical single fused-SDPA call. A constrained plan splits only
    /// query rows, so every row still attends over the complete text+image key/value sequence and
    /// preserves the same projections, RoPE, scale, mask, precision, and output split.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_budgeted(
        &self,
        img: &Array,
        txt: &Array,
        img_cos: &Array,
        img_sin: &Array,
        txt_cos: &Array,
        txt_sin: &Array,
        mask: Option<&Array>,
        plan: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        self.forward_guided(
            img,
            txt,
            img_cos,
            img_sin,
            txt_cos,
            txt_sin,
            mask,
            plan,
            JointGuidance::Ordinary,
        )
    }

    /// Joint attention under `guidance`. PAG: `txt` and any Edit `ref` tokens (`img[n..]`) attend
    /// over the full `[txt, img]` keys and values, while the noise tokens (`img[..n]`) bypass
    /// spatial self-attention and receive `V_noise` before `to_out`. NAG: `txt` rows are
    /// `[positive; negative]`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn forward_guided(
        &self,
        img: &Array,
        txt: &Array,
        img_cos: &Array,
        img_sin: &Array,
        txt_cos: &Array,
        txt_sin: &Array,
        mask: Option<&Array>,
        plan: AttentionPlan<'_>,
        guidance: JointGuidance<'_>,
    ) -> Result<(Array, Array)> {
        let (b, img_seq) = (img.shape()[0], img.shape()[1]);
        let txt_seq = txt.shape()[1];
        let (h, hd) = (self.num_heads, self.head_dim);
        let to_heads = |lin: &AdaptableLinear, x: &Array, seq: i32| -> Result<Array> {
            Ok(lin.forward(x)?.reshape(&[b, seq, h, hd])?)
        };

        let img_k = rms_norm(&to_heads(&self.to_k, img, img_seq)?, &self.norm_k, RMS_EPS)?;
        let img_v = to_heads(&self.to_v, img, img_seq)?;
        let txt_q = rms_norm(
            &to_heads(&self.add_q, txt, txt_seq)?,
            &self.norm_added_q,
            RMS_EPS,
        )?;
        let txt_k = rms_norm(
            &to_heads(&self.add_k, txt, txt_seq)?,
            &self.norm_added_k,
            RMS_EPS,
        )?;
        let txt_v = to_heads(&self.add_v, txt, txt_seq)?;

        let img_k = apply_rope_qwen(&img_k, img_cos, img_sin)?;
        let txt_q = apply_rope_qwen(&txt_q, txt_cos, txt_sin)?;
        let txt_k = apply_rope_qwen(&txt_k, txt_cos, txt_sin)?;

        if let JointGuidance::Pag { target_tokens } = guidance {
            if target_tokens == 0 || target_tokens > img_seq as usize {
                return Err(Error::Msg(format!(
                    "qwen-image PAG: target_tokens ({target_tokens}) must lie in 1..={img_seq}"
                )));
            }
            let target_len = target_tokens as i32;
            let ref_len = img_seq - target_len;
            // Reference rows (edit) are not perturbed: they attend normally in a second call.
            let ref_q = if ref_len > 0 {
                let ref_img = split_sections(img, &[target_len], 1)?.swap_remove(1);
                let ref_cos = img_cos.index((target_len..img_seq, ..));
                let ref_sin = img_sin.index((target_len..img_seq, ..));
                let ref_q = rms_norm(
                    &to_heads(&self.to_q, &ref_img, ref_len)?,
                    &self.norm_q,
                    RMS_EPS,
                )?;
                Some(apply_rope_qwen(&ref_q, &ref_cos, &ref_sin)?)
            } else {
                None
            };
            let (txt_o, img_o) = joint_pag_attention(
                &JointHeads {
                    txt_q: &txt_q,
                    txt_k: &txt_k,
                    txt_v: &txt_v,
                    img_k: &img_k,
                    img_v: &img_v,
                },
                ref_q.as_ref(),
                target_len,
                self.scale,
                mask,
                plan,
            )?;
            let txt_attn = self.to_add_out.forward(&txt_o)?;
            let img_attn = self.to_out.forward(&img_o)?;
            return Ok((img_attn, txt_attn));
        }

        let img_q = rms_norm(&to_heads(&self.to_q, img, img_seq)?, &self.norm_q, RMS_EPS)?;
        let img_q = apply_rope_qwen(&img_q, img_cos, img_sin)?;

        if let JointGuidance::Nag { nag, positive_rows } = guidance {
            let (txt_o, img_o) = joint_nag_attention(
                &JointHeads {
                    txt_q: &txt_q,
                    txt_k: &txt_k,
                    txt_v: &txt_v,
                    img_k: &img_k,
                    img_v: &img_v,
                },
                &img_q,
                positive_rows,
                nag,
                self.scale,
                mask,
                plan,
            )?;
            let txt_attn = self.to_add_out.forward(&txt_o)?;
            let img_attn = self.to_out.forward(&img_o)?;
            return Ok((img_attn, txt_attn));
        }

        // joint [txt, img] over the sequence axis, then to [B, heads, seq, head_dim] for SDPA.
        let q = concatenate_axis(&[&txt_q, &img_q], 1)?.transpose_axes(&[0, 2, 1, 3])?;
        let k = concatenate_axis(&[&txt_k, &img_k], 1)?.transpose_axes(&[0, 2, 1, 3])?;
        let v = concatenate_axis(&[&txt_v, &img_v], 1)?.transpose_axes(&[0, 2, 1, 3])?;

        let o = sdpa_budgeted_bhsd(&q, &k, &v, self.scale, mask, plan)?;
        let joint = txt_seq + img_seq;
        let o = o
            .transpose_axes(&[0, 2, 1, 3])?
            .reshape(&[b, joint, h * hd])?;

        // Split back along the sequence axis at the static text/image boundary: a zero-copy strided
        // split, vs the old pair of arange `take_axis` gathers run 60 blocks × 2 CFG / step (F-114).
        let parts = split_sections(&o, &[txt_seq], 1)?;
        let txt_attn = self.to_add_out.forward(&parts[0])?;
        let img_attn = self.to_out.forward(&parts[1])?;
        Ok((img_attn, txt_attn))
    }
}

/// How one block's joint attention runs.
#[derive(Clone, Copy)]
pub(crate) enum JointGuidance<'a> {
    Ordinary,
    /// Perturbed-attention guidance over the first `target_tokens` image rows (the noise latent).
    Pag {
        target_tokens: usize,
    },
    /// Normalized attention guidance: the text rows are `[positive; negative]`, the first
    /// `positive_rows` of them positive.
    Nag {
        nag: AttnNag<'a>,
        positive_rows: i32,
    },
}

/// Rotated `[B, S, H, D]` heads of the text and image streams.
pub(crate) struct JointHeads<'a> {
    pub(crate) txt_q: &'a Array,
    pub(crate) txt_k: &'a Array,
    pub(crate) txt_v: &'a Array,
    pub(crate) img_k: &'a Array,
    pub(crate) img_v: &'a Array,
}

fn merge_heads(o_bhsd: &Array) -> Result<Array> {
    let s = o_bhsd.shape();
    Ok(o_bhsd
        .transpose_axes(&[0, 2, 1, 3])?
        .reshape(&[s[0], s[2], s[1] * s[3]])?)
}

/// PAG joint attention over `[txt, noise, refs]` in one shared call: text and reference rows
/// (`ref_q`, edit only) attend over every key, while the noise rows take their values. The noise
/// queries are never projected, so `q` is `[txt, refs]` and the span omits its queries
/// ([`PagSpan::without_span_queries`]). Returns `(txt_o, img_o)` as `[B, S, H·D]`.
pub(crate) fn joint_pag_attention(
    heads: &JointHeads<'_>,
    ref_q: Option<&Array>,
    target_len: i32,
    scale: f32,
    mask: Option<&Array>,
    plan: AttentionPlan<'_>,
) -> Result<(Array, Array)> {
    let txt_seq = heads.txt_q.shape()[1];
    let k_all = concatenate_axis(&[heads.txt_k, heads.img_k], 1)?.transpose_axes(&[0, 2, 1, 3])?;
    let v_all = concatenate_axis(&[heads.txt_v, heads.img_v], 1)?.transpose_axes(&[0, 2, 1, 3])?;
    let q = match ref_q {
        Some(rq) => concatenate_axis(&[heads.txt_q, rq], 1)?,
        None => heads.txt_q.clone(),
    };
    let rows = |n: i32| usize::try_from(n.max(0)).unwrap_or(0);
    let o = AttentionOp::attend_bhsd(
        &q.transpose_axes(&[0, 2, 1, 3])?,
        &k_all,
        &v_all,
        scale,
        mask.map_or(AttnMask::None, AttnMask::Additive),
        AttnPolicy::dense()
            .with_plan(plan)
            .with_chunk_axis(AttentionChunkAxis::QueryRows)
            .with_perturbation(AttnPerturbation::PagSpan(
                PagSpan::new(rows(txt_seq), rows(target_len), rows(txt_seq)).without_span_queries(),
            )),
    )?;
    let mut parts = split_sections(&merge_heads(&o)?, &[txt_seq], 1)?;
    let img_o = parts.swap_remove(1);
    let txt_o = parts.swap_remove(0);
    Ok((txt_o, img_o))
}

/// Roles of the packed joint rows `[positive text, noise, refs, negative text]`.
pub(crate) fn nag_joint_layout(
    positive: usize,
    target: usize,
    shared: usize,
    negative: usize,
) -> Result<NagLayout> {
    Ok(NagLayout::joint([
        NagSpan::positive(positive),
        NagSpan::target(target),
        NagSpan::shared(shared),
        NagSpan::negative(negative),
    ])?)
}

/// NAG joint attention: packs `[positive text, image, negative text]`, attends through the shared
/// op and splits back. Returns `(txt_o, img_o)` as `[B, S, H·D]`, text rows `[positive; negative]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn joint_nag_attention(
    heads: &JointHeads<'_>,
    img_q: &Array,
    positive_rows: i32,
    nag: AttnNag<'_>,
    scale: f32,
    mask: Option<&Array>,
    plan: AttentionPlan<'_>,
) -> Result<(Array, Array)> {
    if mask.is_some() {
        return Err(Error::Unsupported(
            "qwen-image NAG: padded caption masks are not supported".into(),
        ));
    }
    let txt_seq = heads.txt_q.shape()[1];
    let img_seq = img_q.shape()[1];
    if !(0..=txt_seq).contains(&positive_rows) {
        return Err(Error::Msg(format!(
            "qwen-image NAG: {positive_rows} positive rows exceed {txt_seq} text rows"
        )));
    }
    let pack = |text: &Array, image: &Array| -> Result<Array> {
        let text = split_sections(text, &[positive_rows], 1)?;
        Ok(concatenate_axis(&[&text[0], image, &text[1]], 1)?.transpose_axes(&[0, 2, 1, 3])?)
    };
    let q = pack(heads.txt_q, img_q)?;
    let k = pack(heads.txt_k, heads.img_k)?;
    let v = pack(heads.txt_v, heads.img_v)?;
    let o = mlx_gen::nag::attend(
        AttnInputs::new(&q, &k, &v).with_nag(nag),
        AttnPolicy::dense()
            .with_plan(plan)
            .with_scale(AttnScale::Explicit(scale)),
    )?;
    let parts = split_sections(
        &merge_heads(&o)?,
        &[positive_rows, positive_rows + img_seq],
        1,
    )?;
    let txt_o = concatenate_axis(&[&parts[0], &parts[2]], 1)?;
    Ok((txt_o, parts[1].clone()))
}

/// Interleaved complex RoPE: pairs `(x_2i, x_2i+1)` rotated by `(cos_i, sin_i)`. `x`:
/// `[B, seq, heads, head_dim]`; `cos`/`sin`: `[seq, head_dim/2]`. The shared
/// [`mlx_gen::qkv::apply_rope`] (SW-6140): the same core `rope_rotate` glue kernel (sc-27453) over
/// the same `[1, seq, 1, head_dim/2]` table broadcast, no casts, as this crate's private copy.
fn apply_rope_qwen(x: &Array, cos: &Array, sin: &Array) -> Result<Array> {
    mlx_gen::qkv::apply_rope(
        x,
        mlx_gen::qkv::RopeTables::new(cos, sin),
        mlx_gen::qkv::RopeStyle::AdjacentPair,
        mlx_gen::qkv::RotationAxes::TokenMajor,
        None,
        mlx_gen::qkv::RopeDtype::Promoted,
    )
}

#[cfg(test)]
mod sc2963 {
    use crate::transformer::compile_test_util::rnd;
    use crate::transformer::set_compile_glue;
    use mlx_gen::attention::AttentionPlan;
    use mlx_gen::testing::max_abs_diff;
    use mlx_gen::Result;
    use mlx_rs::Array;
    use mlx_rs::Dtype::Float32;

    // sc-2963: the compiled RoPE rotation this crate routes through is bit-identical to eager
    // (`max|Δ|=0`).
    #[test]
    fn compiled_rope_rotate_bit_identical_to_eager() {
        let (b, seq, heads, half) = (2i32, 16i32, 2i32, 64i32);
        let xr = rnd(&[b, seq, heads, half], Float32);
        let xi = rnd(&[b, seq, heads, half], Float32);
        let cos = rnd(&[1, seq, 1, half], Float32);
        let sin = rnd(&[1, seq, 1, half], Float32);
        set_compile_glue(false);
        let (er, ei) = mlx_gen::nn::rope_rotate(&xr, &xi, &cos, &sin).unwrap();
        set_compile_glue(true);
        let (cr, ci) = mlx_gen::nn::rope_rotate(&xr, &xi, &cos, &sin).unwrap();
        set_compile_glue(false);
        assert_eq!(max_abs_diff(&cr, &er), 0.0, "rope_rotate real");
        assert_eq!(max_abs_diff(&ci, &ei), 0.0, "rope_rotate imag");
    }

    /// The pre-SW-7518 private PAG split, kept verbatim as the oracle of the shared-op path.
    fn legacy_pag_split(
        heads: &super::JointHeads<'_>,
        ref_q: Option<&mlx_rs::Array>,
        target_len: i32,
        scale: f32,
        plan: mlx_gen::attention::AttentionPlan<'_>,
    ) -> (mlx_rs::Array, mlx_rs::Array) {
        use mlx_gen::attention::sdpa_budgeted_bhsd;
        use mlx_rs::ops::{concatenate_axis, split_sections};
        let s = heads.img_v.shape();
        let (b, h, hd) = (s[0], s[2], s[3]);
        let txt_seq = heads.txt_q.shape()[1];
        let k_all = concatenate_axis(&[heads.txt_k, heads.img_k], 1)
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap();
        let v_all = concatenate_axis(&[heads.txt_v, heads.img_v], 1)
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap();
        let txt_q_bhsd = heads.txt_q.transpose_axes(&[0, 2, 1, 3]).unwrap();
        let txt_o = sdpa_budgeted_bhsd(&txt_q_bhsd, &k_all, &v_all, scale, None, plan)
            .unwrap()
            .transpose_axes(&[0, 2, 1, 3])
            .unwrap()
            .reshape(&[b, txt_seq, h * hd])
            .unwrap();
        let noise_v = split_sections(heads.img_v, &[target_len], 1)
            .unwrap()
            .swap_remove(0);
        let noise_o = noise_v.reshape(&[b, target_len, h * hd]).unwrap();
        let img_o = match ref_q {
            Some(rq) => {
                let ref_len = rq.shape()[1];
                let ref_o = sdpa_budgeted_bhsd(
                    &rq.transpose_axes(&[0, 2, 1, 3]).unwrap(),
                    &k_all,
                    &v_all,
                    scale,
                    None,
                    plan,
                )
                .unwrap()
                .transpose_axes(&[0, 2, 1, 3])
                .unwrap()
                .reshape(&[b, ref_len, h * hd])
                .unwrap();
                concatenate_axis(&[&noise_o, &ref_o], 1).unwrap()
            }
            None => noise_o,
        };
        (txt_o, img_o)
    }

    #[test]
    fn pag_through_the_shared_op_is_bit_identical_to_the_private_split() {
        use mlx_gen::attention::{AttentionBudget, AttentionPlan};
        let (b, h, hd, txt, noise, refs) = (1i32, 2i32, 128i32, 5i32, 6i32, 4i32);
        let scale = (hd as f32).powf(-0.5);
        for (dtype, with_refs) in [
            (Float32, false),
            (Float32, true),
            (mlx_rs::Dtype::Bfloat16, true),
        ] {
            let img = if with_refs { noise + refs } else { noise };
            let mut seed = 0u64;
            let mut r = |s: i32| {
                seed += 1;
                let x = mlx_rs::random::normal::<f32>(
                    &[b, s, h, hd],
                    None,
                    None,
                    Some(&mlx_rs::random::key(seed).unwrap()),
                )
                .unwrap();
                x.as_dtype(dtype).unwrap()
            };
            let (txt_q, txt_k, txt_v) = (r(txt), r(txt), r(txt));
            let (img_k, img_v) = (r(img), r(img));
            let rq = with_refs.then(|| r(refs));
            let heads = super::JointHeads {
                txt_q: &txt_q,
                txt_k: &txt_k,
                txt_v: &txt_v,
                img_k: &img_k,
                img_v: &img_v,
            };
            for plan in [
                AttentionPlan::UNBOUNDED,
                AttentionPlan::budgeted(AttentionBudget::from_score_elements(64, false)),
            ] {
                let (old_txt, old_img) = legacy_pag_split(&heads, rq.as_ref(), noise, scale, plan);
                let (new_txt, new_img) =
                    super::joint_pag_attention(&heads, rq.as_ref(), noise, scale, None, plan)
                        .unwrap();
                assert_eq!(max_abs_diff(&old_txt, &new_txt), 0.0, "text rows {dtype:?}");
                assert_eq!(
                    max_abs_diff(&old_img, &new_img),
                    0.0,
                    "image rows {dtype:?}"
                );
                assert_eq!(new_img.shape(), &[b, img, h * hd]);
            }
        }
    }

    /// The SW-7518 Qwen-Image PAG composition this crate carried until SW-F405 (the text and noise
    /// rows through the shared [`AttnPerturbation::PagPrefix`] over the text queries, the reference
    /// rows through a second family SDPA call, concatenated), kept verbatim as the oracle of the
    /// single shared call over a span without its queries.
    fn retired_pag_prefix_composition(
        heads: &super::JointHeads<'_>,
        ref_q: Option<&Array>,
        target_len: i32,
        scale: f32,
        mask: Option<&Array>,
        plan: AttentionPlan<'_>,
    ) -> Result<(Array, Array)> {
        use super::merge_heads;
        use mlx_gen::attention::{
            sdpa_budgeted_bhsd, AttentionChunkAxis, AttentionOp, AttnMask, AttnPerturbation,
            AttnPolicy,
        };
        use mlx_rs::ops::{concatenate_axis, split_sections};
        let txt_seq = heads.txt_q.shape()[1];
        let k_all =
            concatenate_axis(&[heads.txt_k, heads.img_k], 1)?.transpose_axes(&[0, 2, 1, 3])?;
        let v_all =
            concatenate_axis(&[heads.txt_v, heads.img_v], 1)?.transpose_axes(&[0, 2, 1, 3])?;
        let o = AttentionOp::attend_bhsd(
            &heads.txt_q.transpose_axes(&[0, 2, 1, 3])?,
            &k_all,
            &v_all,
            scale,
            mask.map_or(AttnMask::None, AttnMask::Additive),
            AttnPolicy::dense()
                .with_plan(plan)
                .with_chunk_axis(AttentionChunkAxis::QueryRows)
                .with_perturbation(AttnPerturbation::PagPrefix {
                    prefix_len: txt_seq as usize,
                }),
        )?;
        let mut parts = split_sections(&merge_heads(&o)?, &[txt_seq, txt_seq + target_len], 1)?;
        let noise_o = parts.swap_remove(1);
        let txt_o = parts.swap_remove(0);
        let img_o = match ref_q {
            Some(rq) => {
                let ref_o = sdpa_budgeted_bhsd(
                    &rq.transpose_axes(&[0, 2, 1, 3])?,
                    &k_all,
                    &v_all,
                    scale,
                    mask,
                    plan,
                )?;
                concatenate_axis(&[&noise_o, &merge_heads(&ref_o)?], 1)?
            }
            None => noise_o,
        };
        Ok((txt_o, img_o))
    }

    /// One shared `PagSpan::without_span_queries` call is bit-identical to the retired two-call
    /// composition: text-to-image and edit, in F32 and BF16, unbounded and query-chunked. MLX
    /// twin of the Candle proof of the same name.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition() {
        use mlx_gen::attention::{AttentionBudget, AttentionPlan};
        let (b, h, hd, txt, noise, refs) = (1i32, 2i32, 128i32, 5i32, 6i32, 4i32);
        let scale = (hd as f32).powf(-0.5);
        for (dtype, with_refs) in [
            (Float32, false),
            (Float32, true),
            (mlx_rs::Dtype::Bfloat16, false),
            (mlx_rs::Dtype::Bfloat16, true),
        ] {
            let img = if with_refs { noise + refs } else { noise };
            let mut seed = 0u64;
            let mut r = |s: i32| {
                seed += 1;
                let x = mlx_rs::random::normal::<f32>(
                    &[b, s, h, hd],
                    None,
                    None,
                    Some(&mlx_rs::random::key(seed).unwrap()),
                )
                .unwrap();
                x.as_dtype(dtype).unwrap()
            };
            let (txt_q, txt_k, txt_v) = (r(txt), r(txt), r(txt));
            let (img_k, img_v) = (r(img), r(img));
            let rq = with_refs.then(|| r(refs));
            let heads = super::JointHeads {
                txt_q: &txt_q,
                txt_k: &txt_k,
                txt_v: &txt_v,
                img_k: &img_k,
                img_v: &img_v,
            };
            for plan in [
                AttentionPlan::UNBOUNDED,
                AttentionPlan::budgeted(AttentionBudget::from_score_elements(64, false)),
            ] {
                let case = format!("refs {with_refs} {dtype:?}");
                let (old_txt, old_img) =
                    retired_pag_prefix_composition(&heads, rq.as_ref(), noise, scale, None, plan)
                        .unwrap();
                let (new_txt, new_img) =
                    super::joint_pag_attention(&heads, rq.as_ref(), noise, scale, None, plan)
                        .unwrap();
                assert_eq!(old_img.shape(), new_img.shape(), "{case}");
                assert_eq!(old_img.dtype(), new_img.dtype(), "{case}");
                for (old, new) in [(&old_txt, &new_txt), (&old_img, &new_img)] {
                    assert!(
                        mlx_rs::ops::array_eq(old, new, false)
                            .unwrap()
                            .item::<bool>(),
                        "{case}"
                    );
                }
            }
        }

        crate::model_inference_device::record_model_inference_device();
        #[cfg(feature = "model-inference-proof")]
        println!(
            "\nMODEL_INFERENCE_BODY_COMPLETED transformer::attention::sc2963::shared_pag_span_is_bit_identical_to_the_retired_pag_prefix_composition"
        );
    }

    #[test]
    fn nag_layout_guides_only_noise_rows_and_shares_references() {
        use mlx_gen::gen_core::nag::{NagBranch, NagOutput};
        let (pos, noise, refs, neg) = (7, 16, 9, 4);
        let layout = super::nag_joint_layout(pos, noise, refs, neg).unwrap();
        assert_eq!(layout.target_rows(), noise);
        assert_eq!(
            layout.outputs(),
            vec![
                (NagOutput::Positive, 0..pos),
                (NagOutput::Guided, pos..pos + noise),
                (NagOutput::Positive, pos + noise..pos + noise + refs),
                (
                    NagOutput::Negative,
                    pos + noise + refs..pos + noise + refs + neg
                ),
            ]
        );
        assert_eq!(
            layout.key_ranges(NagBranch::Negative),
            vec![pos..pos + noise + refs + neg]
        );
        assert!(super::nag_joint_layout(pos, noise, refs, 0).is_err());
    }
}
