//! Normalized Attention Guidance (NAG) for [`AttentionOp::attend`].
//!
//! The family packs both prompt branches into one q, k and v and declares the rows with a
//! [`NagLayout`]; see [`gen_core::nag`]. This module selects the rows of each branch, attends twice
//! with the caller's own policy, and combines the generated rows. Each branch runs whole, as
//! ordinary attention would; only the float32 reduction is split into strips.

use std::ops::Range;

use candle_core::{DType, Tensor, D};
use gen_core::nag::{
    normalized_attention_guidance, AttnNag, NagBranch, NagLayout, NagOps, NagOutput,
};
use gen_core::NAG_COMBINE_ROWS;

use crate::attention::{
    enter_exact_attention, is_routed, record_int8_refusal, record_sol_refusal,
    requested_lossy_attention, route_ready, AttentionKernel, AttentionOp, AttnInputs,
    AttnKernelPreference, AttnMask, AttnPerturbation, AttnPolicy, AttnSparseMode,
    ExactAttentionScope,
};
use crate::{CandleError, Result};

/// Guided attention over packed rows: `[B, H, Sq, Dv]` with the rows of `inputs.q` in their packed
/// order.
pub(crate) fn attend(
    nag: AttnNag<'_>,
    inputs: AttnInputs<'_>,
    policy: AttnPolicy<'_>,
) -> Result<Tensor> {
    check(nag, inputs, policy)?;
    if nag.layout.query_ranges(NagBranch::Negative).is_empty() {
        // A query window without a guided row ([`NagLayout::query_window`]): every row is the
        // positive result, and the negative branch has nothing to attend.
        if policy.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        return Branch::gather(nag.layout, NagBranch::Positive, inputs)?.attend(policy);
    }
    let _exact = exact_if_branches_differ(nag.layout, inputs, policy)?;
    let attend_branch = |branch| -> Result<Tensor> {
        if policy.is_cancelled() {
            return Err(CandleError::Canceled);
        }
        Branch::gather(nag.layout, branch, inputs)?.attend(policy)
    };
    let positive = attend_branch(NagBranch::Positive)?;
    let negative = attend_branch(NagBranch::Negative)?;
    combine(nag, &positive, &negative, policy)
}

fn check(nag: AttnNag<'_>, inputs: AttnInputs<'_>, policy: AttnPolicy<'_>) -> Result<()> {
    let unsupported = [
        (
            policy.perturbation != AttnPerturbation::None,
            "another attention perturbation",
        ),
        (
            policy.sparse != AttnSparseMode::Dense,
            "a sparse attention policy",
        ),
        (inputs.sinks.is_some(), "attention sinks"),
        (inputs.rel_pos_bias.is_some(), "a relative-position bias"),
        (
            !matches!(inputs.mask, AttnMask::None | AttnMask::Additive(_)),
            "a causal or sliding mask",
        ),
        // Not `any_composable`: operands may be on the autograd tape when a model built from
        // trainable weights samples. The router already refuses fused kernels for them.
        (
            crate::op_mode::is_composable_mode()
                || policy.kernel == AttnKernelPreference::Differentiable,
            "training",
        ),
    ];
    if let Some((_, what)) = unsupported.iter().find(|(used, _)| *used) {
        return Err(CandleError::Unsupported(format!(
            "NAG cannot be combined with {what}"
        )));
    }

    nag.config
        .validate()
        .map_err(|error| CandleError::Msg(error.to_string()))?;
    if !nag.config.is_active() {
        return Err(CandleError::Msg(
            "inactive NAG must be resolved before attention".into(),
        ));
    }

    let (query_rows, key_rows) = (nag.layout.query_rows(), nag.layout.key_rows());
    let rows = |x: &Tensor| match *x.dims() {
        [batch, _, rows, _] if batch > 0 => Some(rows),
        _ => None,
    };
    if rows(inputs.q) != Some(query_rows)
        || rows(inputs.k) != Some(key_rows)
        || rows(inputs.v) != Some(key_rows)
    {
        return Err(CandleError::Msg(format!(
            "NAG layout has {query_rows} query and {key_rows} key rows, got q {:?}, k {:?}, v {:?}",
            inputs.q.dims(),
            inputs.k.dims(),
            inputs.v.dims(),
        )));
    }
    if let Some(mask) = inputs.mask.as_additive() {
        if !matches!(*mask.dims(), [.., rows, keys] if keys == key_rows && (rows == 1 || rows == query_rows))
        {
            return Err(CandleError::Msg(format!(
                "NAG mask must end in [1 | {query_rows}, {key_rows}], got {:?}",
                mask.dims(),
            )));
        }
    }
    Ok(())
}

/// The operands of one branch. A contiguous selection is a view of the packed operands.
struct Branch {
    q: Tensor,
    k: Tensor,
    v: Tensor,
    mask: Option<Tensor>,
}

impl Branch {
    fn gather(layout: &NagLayout, branch: NagBranch, inputs: AttnInputs<'_>) -> Result<Self> {
        let (queries, keys) = (layout.query_ranges(branch), layout.key_ranges(branch));
        let mask = inputs
            .mask
            .as_additive()
            .map(|mask| {
                let mask = gather_rows(mask, mask.rank() - 1, &keys)?;
                let axis = mask.rank() - 2;
                if mask.dim(axis)? == 1 {
                    Ok::<_, CandleError>(mask)
                } else {
                    gather_rows(&mask, axis, &queries)
                }
            })
            .transpose()?;
        Ok(Self {
            q: gather_rows(inputs.q, 2, &queries)?,
            k: gather_rows(inputs.k, 2, &keys)?,
            v: gather_rows(inputs.v, 2, &keys)?,
            mask,
        })
    }

    fn attend(&self, policy: AttnPolicy<'_>) -> Result<Tensor> {
        let inputs = AttnInputs::new(&self.q, &self.k, &self.v);
        AttentionOp::attend(
            match &self.mask {
                Some(mask) => inputs.with_mask(AttnMask::Additive(mask)),
                None => inputs,
            },
            policy,
        )
    }
}

fn gather_rows(x: &Tensor, axis: usize, ranges: &[Range<usize>]) -> Result<Tensor> {
    let mut parts = ranges
        .iter()
        .map(|rows| x.narrow(axis, rows.start, rows.len()))
        .collect::<candle_core::Result<Vec<_>>>()?;
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    Ok(Tensor::cat(&parts, axis)?)
}

/// Hold the exact kernels for both branches when a lossy opt-in would approximate them differently.
///
/// The branches can differ in shape: with reference rows the negative branch has more keys than
/// queries, which Sol refuses. NAG would then multiply the approximation error by `phi`. The
/// refusals that made the branches differ are counted here, because the exact scope hides them from
/// the calls that follow.
fn exact_if_branches_differ(
    layout: &NagLayout,
    inputs: AttnInputs<'_>,
    policy: AttnPolicy<'_>,
) -> Result<Option<ExactAttentionScope>> {
    if !is_routed(policy) || !requested_lossy_attention().any() {
        return Ok(None);
    }
    let route = |branch| -> Result<_> {
        let Branch { q, k, v, mask } = Branch::gather(layout, branch, inputs)?;
        let (kernel, refusals, _) = route_ready(&q, &k, &v, mask.as_ref());
        Ok((kernel, refusals))
    };
    let (positive, positive_refusals) = route(NagBranch::Positive)?;
    let (negative, negative_refusals) = route(NagBranch::Negative)?;
    if !needs_exact(positive, negative) {
        return Ok(None);
    }
    for refusals in [positive_refusals, negative_refusals] {
        if let Some(refusal) = refusals.int8 {
            record_int8_refusal(refusal);
        }
        if let Some(refusal) = refusals.sol {
            record_sol_refusal(refusal);
        }
    }
    Ok(Some(enter_exact_attention()))
}

fn needs_exact(positive: AttentionKernel, negative: AttentionKernel) -> bool {
    let lossy = |kernel| matches!(kernel, AttentionKernel::Sol | AttentionKernel::Int8);
    positive != negative && (lossy(positive) || lossy(negative))
}

/// Put the two branch results back in packed query order and guide the target rows.
fn combine(
    nag: AttnNag<'_>,
    positive: &Tensor,
    negative: &Tensor,
    policy: AttnPolicy<'_>,
) -> Result<Tensor> {
    let (batch, heads, _, dim) = positive.dims4()?;
    // The reduction runs over complete feature channels, so the heads are joined first.
    let flatten = |x: &Tensor, start: usize, rows: usize| {
        x.narrow(2, start, rows)?
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, rows, heads * dim))
    };
    // Rows already taken from each branch result.
    let (mut positive_row, mut negative_row) = (0, 0);
    let mut parts = Vec::new();
    for (output, rows) in nag.layout.outputs() {
        let rows = rows.len();
        match output {
            NagOutput::Positive => {
                parts.push(flatten(positive, positive_row, rows)?);
                positive_row += rows;
            }
            NagOutput::Negative => {
                parts.push(flatten(negative, negative_row, rows)?);
                negative_row += rows;
            }
            NagOutput::Guided => {
                for start in (0..rows).step_by(NAG_COMBINE_ROWS) {
                    if policy.is_cancelled() {
                        return Err(CandleError::Canceled);
                    }
                    let strip = (rows - start).min(NAG_COMBINE_ROWS);
                    let pos = flatten(positive, positive_row + start, strip)?;
                    let neg = flatten(negative, negative_row + start, strip)?;
                    parts.push(normalized_attention_guidance(
                        &TensorNagOps,
                        &pos,
                        &neg,
                        pos.dims(),
                        nag.config,
                    )?);
                }
                positive_row += rows;
                negative_row += rows;
            }
        }
    }
    let joined = if parts.len() == 1 {
        parts.remove(0)
    } else {
        Tensor::cat(&parts, 1)?
    };
    Ok(joined
        .reshape((batch, nag.layout.query_rows(), heads, dim))?
        .transpose(1, 2)?)
}

struct TensorNagOps;

/// Lift a Candle result into the backend-neutral one through [`CandleError`].
fn ge<T>(result: candle_core::Result<T>) -> gen_core::Result<T> {
    result.map_err(|error| CandleError::from(error).into())
}

impl NagOps for TensorNagOps {
    type Tensor = Tensor;

    fn shape_matches(&self, x: &Tensor, shape: &[usize]) -> bool {
        x.dims() == shape
    }

    fn float32(&self, x: &Tensor) -> gen_core::Result<Tensor> {
        ge(x.to_dtype(DType::F32))
    }

    fn cast_like(&self, x: &Tensor, like: &Tensor) -> gen_core::Result<Tensor> {
        ge(x.to_dtype(like.dtype()))
    }

    fn sub(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.sub(b))
    }

    fn mul(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.broadcast_mul(b))
    }

    fn div(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
        ge(a.broadcast_div(b))
    }

    fn axpy(&self, a: f32, x: &Tensor, b: f32, y: &Tensor) -> gen_core::Result<Tensor> {
        let yb = ge(y.affine(b as f64, 0.0))?;
        if a == 1.0 {
            return ge(x.add(&yb));
        }
        let ax = ge(x.affine(a as f64, 0.0))?;
        ge(ax.add(&yb))
    }

    fn clamp_min(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
        ge(x.clamp(s, f32::INFINITY))
    }

    fn clamp_max(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
        ge(x.clamp(f32::NEG_INFINITY, s))
    }

    fn channel_l1(&self, x: &Tensor, _shape: &[usize]) -> gen_core::Result<Tensor> {
        ge(x.abs().and_then(|x| x.sum_keepdim(D::Minus1)))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{
        attention_budget_from_usize, attention_path_counts, chunk_probe, enter_int8_attention,
        enter_sol_attention, launches_heads_whole, takes_metal_sdpa, AttentionBudget,
        AttentionPlan, AttnChunkAxis, AttnScale, FlashRefusal, Int8AttentionConfig,
        LossyAttentionOptIns, SolConfig,
    };
    use crate::op_mode::{with_op_mode, OpMode};
    use candle_core::{Device, Var};
    use gen_core::nag::NagSpan;
    use gen_core::{CancelFlag, NagConfig};

    /// The family code at `fee979c197`, before the shared op: Krea's `NagTokenLayout::attend` and
    /// `sdpa_planned`, Z-Image's NAG arm, and the reducer both used. Copied verbatim except for crate
    /// paths, the execution-recorder calls, and the reducer's trait, whose one Candle implementation
    /// is written out as inherent methods. It must not call any helper of the new op.
    mod oracle {
        use crate::attention::{AttentionOp, AttentionPlan};
        use crate::{CandleError, Result};
        use candle_core::{DType, Tensor};
        use candle_nn::ops::softmax_last_dim;

        fn ge<T>(r: candle_core::Result<T>) -> gen_core::Result<T> {
            r.map_err(|e| CandleError::from(e).into())
        }

        struct CandleLatentOps;

        impl CandleLatentOps {
            fn sub(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
                ge(a.sub(b))
            }
            fn axpy(&self, a: f32, x: &Tensor, b: f32, y: &Tensor) -> gen_core::Result<Tensor> {
                let yb = ge(y.affine(b as f64, 0.0))?;
                if a == 1.0 {
                    return ge(x.add(&yb));
                }
                let ax = ge(x.affine(a as f64, 0.0))?;
                ge(ax.add(&yb))
            }
            fn mul(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
                ge(a.broadcast_mul(b))
            }
            fn div(&self, a: &Tensor, b: &Tensor) -> gen_core::Result<Tensor> {
                ge(a.broadcast_div(b))
            }
            fn clamp_min(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
                ge(x.clamp(s, f32::INFINITY))
            }
            fn clamp_max(&self, x: &Tensor, s: f32) -> gen_core::Result<Tensor> {
                ge(x.clamp(f32::NEG_INFINITY, s))
            }
            fn nag_shape_matches(&self, x: &Tensor, shape: &[usize]) -> bool {
                x.dims() == shape
            }
            fn float32(&self, x: &Tensor) -> gen_core::Result<Tensor> {
                ge(x.to_dtype(candle_core::DType::F32))
            }
            fn cast_like(&self, x: &Tensor, like: &Tensor) -> gen_core::Result<Tensor> {
                ge(x.to_dtype(like.dtype()))
            }
            fn channel_l1(&self, x: &Tensor, _: &[usize]) -> gen_core::Result<Tensor> {
                ge(x.abs().and_then(|x| x.sum_keepdim(candle_core::D::Minus1)))
            }
        }

        fn normalized_attention_guidance(
            ops: &CandleLatentOps,
            positive: &Tensor,
            negative: &Tensor,
            shape: &[usize],
            config: &gen_core::NagConfig,
        ) -> gen_core::Result<Tensor> {
            config
                .validate()
                .map_err(|e| gen_core::Error::Msg(e.to_string()))?;
            if !config.is_active() {
                return Ok(positive.clone());
            }
            if shape.is_empty()
                || shape.contains(&0)
                || !ops.nag_shape_matches(positive, shape)
                || !ops.nag_shape_matches(negative, shape)
            {
                return Err(gen_core::Error::Msg(
                    "NAG requires matching nonempty attention shapes".into(),
                ));
            }
            let pos = ops.float32(positive)?;
            let delta = ops.sub(&pos, &ops.float32(negative)?)?;
            let guided = ops.axpy(1.0, &pos, config.phi, &delta)?;
            drop(delta);
            let pos_norm = ops.clamp_min(&ops.channel_l1(&pos, shape)?, f32::EPSILON)?;
            let guided_norm = ops.clamp_min(&ops.channel_l1(&guided, shape)?, f32::EPSILON)?;
            let ratio = ops.div(&guided_norm, &pos_norm)?;
            let scale = ops.div(&ops.clamp_max(&ratio, config.tau)?, &ratio)?;
            let normalized = ops.mul(&guided, &scale)?;
            let result = ops.axpy(config.alpha, &normalized, 1.0 - config.alpha, &pos)?;
            ops.cast_like(&result, positive)
        }

        pub fn normalized_attention_guidance_bhsd(
            positive: &Tensor,
            negative: &Tensor,
            config: &gen_core::NagConfig,
            plan: AttentionPlan<'_>,
        ) -> Result<Tensor> {
            let (batch, heads, tokens, dim) = positive.dims4()?;
            if positive.dims() != negative.dims() || tokens == 0 {
                return Err(CandleError::Msg(
                    "NAG requires matching nonempty attention outputs".into(),
                ));
            }
            let mut strips = Vec::with_capacity(tokens.div_ceil(128));
            for start in (0..tokens).step_by(128) {
                if plan.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                let rows = (tokens - start).min(128);
                let strip = |x: &Tensor| {
                    x.narrow(2, start, rows)?
                        .transpose(1, 2)?
                        .contiguous()?
                        .reshape((batch, rows, heads * dim))
                };
                let pos = strip(positive)?;
                let neg = strip(negative)?;
                let guided =
                    normalized_attention_guidance(&CandleLatentOps, &pos, &neg, pos.dims(), config)
                        .map_err(|e| CandleError::Msg(e.to_string()))?;
                if rows == tokens {
                    return Ok(guided);
                }
                strips.push(guided);
            }
            Ok(Tensor::cat(&strips, 1)?)
        }

        pub fn sdpa_planned(
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            scale: f64,
            plan: AttentionPlan<'_>,
        ) -> Result<Tensor> {
            let (b, h, sq, _d) = q.dims4()?;
            let sk = k.dim(2)?;
            let head_plan = plan
                .budget
                .head_chunks(b as u64, h as u64, sq as u64, sk as u64);
            let fused = crate::attention::route_attention_kernel(q, k, v, None).is_fused();
            if fused || !head_plan.chunks_heads() {
                return AttentionOp::attend_bhsd(q, k, v, scale, None, softmax_last_dim, plan);
            }
            let heads_per_chunk = head_plan.heads_per_chunk() as usize;
            let mut chunks = Vec::new();
            let mut start = 0;
            while start < h {
                if plan.is_cancelled() {
                    return Err(CandleError::Canceled);
                }
                let len = heads_per_chunk.min(h - start);
                chunks.push(AttentionOp::attend_bhsd(
                    &q.narrow(1, start, len)?,
                    &k.narrow(1, start, len)?,
                    &v.narrow(1, start, len)?,
                    scale,
                    None,
                    softmax_last_dim,
                    plan,
                )?);
                start += len;
            }
            Ok(Tensor::cat(&chunks, 1)?)
        }

        /// Krea: `[positive text, references, target, negative text]`, returned as `[B, S, H*D]`.
        pub struct NagTokenLayout<'a> {
            pub config: &'a gen_core::NagConfig,
            pub image_start: usize,
            pub target_start: usize,
            pub negative_start: usize,
        }

        impl NagTokenLayout<'_> {
            pub fn attend(
                self,
                q: &Tensor,
                k: &Tensor,
                v: &Tensor,
                scale: f64,
                plan: AttentionPlan<'_>,
            ) -> Result<Tensor> {
                let Self {
                    config,
                    image_start,
                    target_start,
                    negative_start,
                } = self;
                let (batch, heads, length, head_dim) = q.dims4()?;
                let attend =
                    |query_start: usize, query_end: usize, key_start: usize, key_end: usize| {
                        sdpa_planned(
                            &q.narrow(2, query_start, query_end - query_start)?,
                            &k.narrow(2, key_start, key_end - key_start)?,
                            &v.narrow(2, key_start, key_end - key_start)?,
                            scale,
                            plan,
                        )
                    };
                let positive = attend(0, negative_start, 0, negative_start)?;
                let negative = attend(target_start, length, image_start, length)?;
                let target_len = negative_start - target_start;
                let flatten = |x: &Tensor| {
                    x.transpose(1, 2)?
                        .contiguous()?
                        .reshape((batch, x.dim(2)?, heads * head_dim))
                };
                let guided = normalized_attention_guidance_bhsd(
                    &positive.narrow(2, target_start, target_len)?,
                    &negative.narrow(2, 0, target_len)?,
                    config,
                    plan,
                )?;
                let parts = [
                    flatten(&positive.narrow(2, 0, target_start)?)?,
                    guided,
                    flatten(&negative.narrow(2, target_len, length - negative_start)?)?,
                ];
                Ok(Tensor::cat(&parts, 1)?)
            }
        }

        fn additive_mask(
            mask: Option<&Tensor>,
            dtype: DType,
        ) -> candle_core::Result<Option<Tensor>> {
            mask.map(|mask| {
                let mask = mask.unsqueeze(1)?.unsqueeze(2)?.to_dtype(dtype)?;
                (mask - 1.0)? * 1e9
            })
            .transpose()
        }

        fn attention_basic(
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            mask: Option<&Tensor>,
            scale: f64,
            attention_plan: AttentionPlan<'_>,
        ) -> Result<Tensor> {
            let m = additive_mask(mask, q.dtype())?;
            AttentionOp::attend_bhsd(q, k, v, scale, m.as_ref(), softmax_last_dim, attention_plan)
        }

        pub struct PreparedNag<'a> {
            pub config: &'a gen_core::NagConfig,
            pub image_tokens: usize,
            pub positive_caption_tokens: usize,
            pub attention_mask: Option<&'a Tensor>,
            pub negative_mask: Option<&'a Tensor>,
        }

        /// Z-Image: `[target image, positive caption, negative caption]` with one 1/0 key-padding
        /// mask per branch, returned as `[B, S, H*D]`.
        pub fn z_image(
            nag: PreparedNag<'_>,
            q: &Tensor,
            k: &Tensor,
            v: &Tensor,
            attention_plan: AttentionPlan<'_>,
        ) -> Result<Tensor> {
            let (b, n_heads, seq_len, head_dim) = q.dims4()?;
            let scale = 1.0 / (head_dim as f64).sqrt();
            let pos_end = nag.image_tokens + nag.positive_caption_tokens;
            let neg_len = seq_len - pos_end;
            let pos = attention_basic(
                &q.narrow(2, 0, pos_end)?,
                &k.narrow(2, 0, pos_end)?,
                &v.narrow(2, 0, pos_end)?,
                nag.attention_mask,
                scale,
                attention_plan,
            )?;
            let branch = |x: &Tensor| {
                Tensor::cat(
                    &[
                        x.narrow(2, 0, nag.image_tokens)?,
                        x.narrow(2, pos_end, neg_len)?,
                    ],
                    2,
                )
            };
            let neg = attention_basic(
                &branch(q)?,
                &branch(k)?,
                &branch(v)?,
                nag.negative_mask,
                scale,
                attention_plan,
            )?;
            let image = normalized_attention_guidance_bhsd(
                &pos.narrow(2, 0, nag.image_tokens)?,
                &neg.narrow(2, 0, nag.image_tokens)?,
                nag.config,
                attention_plan,
            )?;
            let caption = |x: &Tensor, len| {
                x.narrow(2, nag.image_tokens, len)?
                    .transpose(1, 2)?
                    .contiguous()?
                    .reshape((b, len, n_heads * head_dim))
            };
            Ok(Tensor::cat(
                &[
                    image,
                    caption(&pos, nag.positive_caption_tokens)?,
                    caption(&neg, neg_len)?,
                ],
                1,
            )?)
        }
    }

    const HEADS: usize = 6;
    const DIM: usize = 8;
    /// Krea computed its attention scale this way, Z-Image as `1 / sqrt(d)`.
    fn krea_scale() -> f64 {
        (DIM as f64).powf(-0.5)
    }

    fn config() -> NagConfig {
        NagConfig {
            negative_prompt: "blurry".into(),
            phi: 4.0,
            tau: 2.5,
            alpha: 0.25,
        }
    }

    /// Deterministic `[.., rows, columns]` values with a different distribution in each row.
    fn noise(seed: u64, shape: [usize; 4], dtype: DType) -> Tensor {
        let mut state = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let values: Vec<f32> = (0..shape.iter().product::<usize>())
            .map(|i| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                let uniform = (state >> 40) as f32 / (1u64 << 24) as f32;
                let row = (i / shape[3]) % shape[2];
                (uniform - 0.5) * 3.0 + (row % 7) as f32 * 0.15
            })
            .collect();
        Tensor::from_vec(values, &shape, &Device::Cpu)
            .unwrap()
            .to_dtype(dtype)
            .unwrap()
    }

    struct Operands {
        q: Tensor,
        k: Tensor,
        v: Tensor,
    }

    impl Operands {
        fn new(query_rows: usize, key_rows: usize) -> Self {
            Self::with_dtype(query_rows, key_rows, DType::F32)
        }

        fn with_dtype(query_rows: usize, key_rows: usize, dtype: DType) -> Self {
            Self {
                q: noise(1, [1, HEADS, query_rows, DIM], dtype),
                k: noise(2, [1, HEADS, key_rows, DIM], dtype),
                v: noise(3, [1, HEADS, key_rows, DIM], dtype),
            }
        }

        /// The strided `[B, S, H, D] -> [B, H, S, D]` view Krea passes.
        fn transposed(self) -> Self {
            let strided = |x: Tensor| {
                let x = x.transpose(1, 2).unwrap().contiguous().unwrap();
                x.transpose(1, 2).unwrap()
            };
            let Self { q, k, v } = self;
            Self {
                q: strided(q),
                k: strided(k),
                v: strided(v),
            }
        }

        fn inputs(&self) -> AttnInputs<'_> {
            AttnInputs::new(&self.q, &self.k, &self.v)
        }

        fn guided(&self, layout: &NagLayout, policy: AttnPolicy<'_>) -> Result<Tensor> {
            let config = config();
            AttentionOp::attend(
                self.inputs().with_nag(AttnNag {
                    layout,
                    config: &config,
                }),
                policy,
            )
        }

        /// Ordinary attention over hand-picked rows, through the entry point the families used.
        fn rows(&self, queries: &[usize], keys: &[usize], mask: Option<&Tensor>) -> Tensor {
            AttentionOp::attend_bhsd(
                &select(&self.q, 2, queries),
                &select(&self.k, 2, keys),
                &select(&self.v, 2, keys),
                1.0 / (DIM as f64).sqrt(),
                mask,
                candle_nn::ops::softmax_last_dim,
                AttentionPlan::UNBOUNDED,
            )
            .unwrap()
        }
    }

    fn select(x: &Tensor, axis: usize, rows: &[usize]) -> Tensor {
        let rows: Vec<u32> = rows.iter().map(|&row| row as u32).collect();
        let index = Tensor::new(rows, &Device::Cpu).unwrap();
        x.index_select(&index, axis).unwrap()
    }

    /// `[B, H, S, D]` to the `[B, S, H*D]` the families gate and project.
    fn flat(x: &Tensor) -> Tensor {
        let (b, _, s, _) = x.dims4().unwrap();
        let x = x.transpose(1, 2).unwrap().contiguous().unwrap();
        x.reshape((b, s, ())).unwrap()
    }

    fn bits(x: &Tensor) -> Vec<u32> {
        let x = x.to_dtype(DType::F32).unwrap().flatten_all().unwrap();
        let values = x.to_vec1::<f32>().unwrap();
        assert!(values.iter().all(|v| v.is_finite()));
        values.into_iter().map(f32::to_bits).collect()
    }

    #[track_caller]
    fn assert_bits(actual: &Tensor, expected: &Tensor, case: &str) {
        assert_eq!(actual.dtype(), expected.dtype(), "{case}");
        assert_eq!(actual.dims(), expected.dims(), "{case}");
        // Half precision widens to f32 without loss, so equal f32 bits mean equal stored bits.
        assert!(bits(actual) == bits(expected), "{case}: bits differ");
    }

    fn max_abs_diff(a: &Tensor, b: &Tensor) -> f32 {
        let diff = (a - b).unwrap().abs().unwrap();
        diff.max_all().unwrap().to_scalar::<f32>().unwrap()
    }

    fn krea_layout(positive: usize, refs: usize, target: usize, negative: usize) -> NagLayout {
        NagLayout::joint([
            NagSpan::positive(positive),
            NagSpan::shared(refs),
            NagSpan::target(target),
            NagSpan::negative(negative),
        ])
        .unwrap()
    }

    fn krea_policy(plan: AttentionPlan<'_>) -> AttnPolicy<'_> {
        AttnPolicy::dense()
            .with_plan(plan)
            .with_chunk_axis(AttnChunkAxis::Heads)
    }

    fn old_krea(
        x: &Operands,
        [positive, refs, target]: [usize; 3],
        plan: AttentionPlan<'_>,
    ) -> Tensor {
        oracle::NagTokenLayout {
            config: &config(),
            image_start: positive,
            target_start: positive + refs,
            negative_start: positive + refs + target,
        }
        .attend(&x.q, &x.k, &x.v, krea_scale(), plan)
        .unwrap()
    }

    #[test]
    fn krea_layout_matches_old_algorithm_bitwise() {
        for (positive, negative) in [(5, 3), (2, 9), (4, 4)] {
            for target in [1, 127, 128, 129, 300] {
                for refs in [0, 2 * target] {
                    let total = positive + refs + target + negative;
                    let x = Operands::new(total, total).transposed();
                    let layout = krea_layout(positive, refs, target, negative);
                    let scores = layout.branch_shapes().map(|(q, k)| q * k);
                    let head = scores[0].max(scores[1]);
                    for (name, budget) in [
                        ("unbounded", usize::MAX),
                        ("head chunks", 2 * head),
                        ("query rows", head.div_ceil(4)),
                    ] {
                        let case = format!("{positive}+{refs}+{target}+{negative} {name}");
                        let plan = AttentionPlan::budgeted(attention_budget_from_usize(budget));
                        let old = old_krea(&x, [positive, refs, target], plan);
                        chunk_probe::reset();
                        let new = x.guided(&layout, krea_policy(plan)).unwrap();
                        assert_bits(&flat(&new), &old, &case);
                        let heads = chunk_probe::last_head_chunk_count();
                        let rows = chunk_probe::max_chunk_count();
                        let chunked = match name {
                            "unbounded" => heads == 1 && rows == 1,
                            "head chunks" => heads > 1 && rows == 1,
                            _ => heads == HEADS && rows > 1,
                        };
                        assert!(chunked, "{case}: {heads} head and {rows} row chunks");
                    }
                }
            }
        }
    }

    #[test]
    fn krea_half_precision_matches_old_algorithm_bitwise() {
        let x = Operands::with_dtype(266, 266, DType::F16).transposed();
        let old = old_krea(&x, [5, 129, 129], AttentionPlan::UNBOUNDED);
        let new = x
            .guided(
                &krea_layout(5, 129, 129, 3),
                krea_policy(AttentionPlan::UNBOUNDED),
            )
            .unwrap();
        assert_bits(&flat(&new), &old, "f16");
    }

    #[test]
    fn krea_oracle_rejects_swapped_spans() {
        let x = Operands::new(24, 24).transposed();
        let old = old_krea(&x, [4, 6, 10], AttentionPlan::UNBOUNDED);
        let swapped = NagLayout::joint([
            NagSpan::shared(4),
            NagSpan::positive(6),
            NagSpan::target(10),
            NagSpan::negative(4),
        ])
        .unwrap();
        let new = x
            .guided(&swapped, krea_policy(AttentionPlan::UNBOUNDED))
            .unwrap();
        assert!(bits(&flat(&new)) != bits(&old));
    }

    /// `powf(-0.5)` and `1 / sqrt(d)` can differ in the last bit of the f64. The difference must
    /// not reach the dtype the scores are scaled in.
    #[test]
    fn krea_scale_rounds_to_the_default_scale() {
        for dim in [16usize, 30, 48, 64, 96, 120, 128] {
            let old = (dim as f64).powf(-0.5);
            let new = gen_core::attention::effective_scale_f64(dim, AttnScale::Default);
            assert_eq!((old as f32).to_bits(), (new as f32).to_bits(), "{dim}");
            assert_eq!(half::bf16::from_f64(old), half::bf16::from_f64(new));
            assert_eq!(half::f16::from_f64(old), half::f16::from_f64(new));
        }
    }

    fn z_layout(image: usize, positive: usize, negative: usize) -> NagLayout {
        NagLayout::joint([
            NagSpan::target(image),
            NagSpan::positive(positive),
            NagSpan::negative(negative),
        ])
        .unwrap()
    }

    /// A `[1, ones + tail]` key mask in Z-Image's 1/0 form.
    fn key_mask(ones: usize, tail: &[f32]) -> Tensor {
        let mut values = vec![1f32; ones];
        values.extend(tail);
        let len = values.len();
        Tensor::from_vec(values, (1, len), &Device::Cpu).unwrap()
    }

    fn additive(mask: &Tensor) -> Tensor {
        let mask = mask.unsqueeze(1).unwrap().unsqueeze(2).unwrap();
        ((mask - 1.0).unwrap() * 1e9).unwrap()
    }

    fn old_z_image(
        x: &Operands,
        [image_tokens, positive_caption_tokens]: [usize; 2],
        [attention_mask, negative_mask]: [Option<&Tensor>; 2],
        plan: AttentionPlan<'_>,
    ) -> Tensor {
        let nag = oracle::PreparedNag {
            config: &config(),
            image_tokens,
            positive_caption_tokens,
            attention_mask,
            negative_mask,
        };
        oracle::z_image(nag, &x.q, &x.k, &x.v, plan).unwrap()
    }

    #[test]
    fn z_image_layout_matches_old_algorithm_bitwise() {
        let config = config();
        let (long, short) = ([1.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        for image in [1, 127, 128, 129, 300] {
            for (positive, negative) in [(&long[..], &short[..]), (&short[..], &long[..])] {
                let captions = [positive.len(), negative.len()];
                let layout = z_layout(image, captions[0], captions[1]);
                let x = Operands::new(layout.query_rows(), layout.key_rows());
                let pos_mask = key_mask(image, positive);
                let neg_mask = key_mask(image, negative);
                let packed = additive(&key_mask(image, &[positive, negative].concat()));
                for masked in [false, true] {
                    for budget in [usize::MAX, HEADS * (image + long.len()) * 2] {
                        let case = format!("{image}+{captions:?} masked {masked} {budget}");
                        let plan = AttentionPlan::budgeted(attention_budget_from_usize(budget));
                        let masks = [&pos_mask, &neg_mask].map(|mask| masked.then_some(mask));
                        let old = old_z_image(&x, [image, captions[0]], masks, plan);
                        let mut inputs = x.inputs().with_nag(AttnNag {
                            layout: &layout,
                            config: &config,
                        });
                        if masked {
                            inputs = inputs.with_mask(AttnMask::Additive(&packed));
                        }
                        chunk_probe::reset();
                        let new = AttentionOp::attend(inputs, AttnPolicy::dense().with_plan(plan))
                            .unwrap();
                        assert_bits(&flat(&new), &old, &case);
                        let chunked = chunk_probe::max_chunk_count() > 1;
                        assert_eq!(chunked, budget != usize::MAX, "{case}");
                    }
                }
            }
        }
    }

    /// SW-7522: a query block of a chunked cross-attention is one window of the declared layout.
    /// A window without a guided row is the positive branch alone, bit for bit, and a window with
    /// guided rows is that window of the whole call.
    #[test]
    fn query_windows_of_a_cross_layout_match_the_whole_call() {
        let layout = NagLayout::new(
            [NagSpan::shared(6), NagSpan::target(5), NagSpan::shared(3)],
            [NagSpan::positive(4), NagSpan::negative(3)],
        )
        .unwrap();
        let x = Operands::new(14, 7);
        let whole = x.guided(&layout, AttnPolicy::dense()).unwrap();
        let window = |start: usize, len: usize| {
            let config = config();
            let window = layout.query_window(start, len).unwrap();
            let q = x.q.narrow(2, start, len).unwrap();
            AttentionOp::attend(
                AttnInputs::new(&q, &x.k, &x.v).with_nag(AttnNag {
                    layout: &window,
                    config: &config,
                }),
                AttnPolicy::dense(),
            )
            .unwrap()
        };
        let reference_rows: Vec<usize> = (0..6).collect();
        let positive_keys: Vec<usize> = (0..4).collect();
        assert_bits(
            &window(0, 6),
            &x.rows(&reference_rows, &positive_keys, None),
            "a window without a guided row is the positive result",
        );
        for (start, len) in [(4, 5), (6, 8), (11, 3), (0, 14)] {
            let part = window(start, len);
            assert!(
                max_abs_diff(&part, &whole.narrow(2, start, len).unwrap()) < 1e-6,
                "window {start}+{len}"
            );
        }
    }

    #[test]
    fn z_image_oracle_rejects_swapped_spans() {
        let x = Operands::new(20, 20);
        let old = old_z_image(&x, [10, 5], [None, None], AttentionPlan::UNBOUNDED);
        let swapped = NagLayout::joint([
            NagSpan::target(10),
            NagSpan::negative(5),
            NagSpan::positive(5),
        ])
        .unwrap();
        let new = x.guided(&swapped, AttnPolicy::dense()).unwrap();
        assert!(bits(&flat(&new)) != bits(&old));
    }

    /// Z-Image drops a caption's padding when it can, so one branch may have a mask and the other
    /// not. The packed call masks both, with a zero term for the branch that had none. On CPU that
    /// changes no bit; on CUDA the mask also moves the unmasked branch off the fused kernel.
    #[test]
    fn mask_of_one_branch_is_a_zero_term_for_the_other() {
        let config = config();
        let x = Operands::new(20, 20);
        let caption = [1.0, 0.0, 1.0, 1.0];
        let neg_mask = key_mask(10, &caption);
        let masks = [None, Some(&neg_mask)];
        let old = old_z_image(&x, [10, 6], masks, AttentionPlan::UNBOUNDED);
        let packed = additive(&key_mask(16, &caption));
        let nag = AttnNag {
            layout: &z_layout(10, 6, 4),
            config: &config,
        };
        let inputs = x.inputs().with_mask(AttnMask::Additive(&packed));
        let new = AttentionOp::attend(inputs.with_nag(nag), AttnPolicy::dense()).unwrap();
        assert_bits(&flat(&new), &old, "one masked branch");
    }

    /// The NAG-off route: no layout, the same policy.
    #[test]
    fn ordinary_attention_is_unchanged_without_a_layout() {
        let x = Operands::new(40, 40).transposed();
        for budget in [usize::MAX, 4 * 40 * 40, 40 * 7] {
            let plan = AttentionPlan::budgeted(attention_budget_from_usize(budget));
            let old = oracle::sdpa_planned(&x.q, &x.k, &x.v, krea_scale(), plan).unwrap();
            let new = AttentionOp::attend(x.inputs(), krea_policy(plan)).unwrap();
            assert_bits(&new, &old, &format!("budget {budget}"));
        }
    }

    fn rows<const N: usize>(ranges: [Range<usize>; N]) -> Vec<usize> {
        ranges.into_iter().flatten().collect()
    }

    /// The query and key rows one branch may use.
    struct BranchRows {
        queries: Vec<usize>,
        keys: Vec<usize>,
    }

    /// `[B, S, H*D]` built by hand: two ordinary calls, then each packed row on its own, reduced by
    /// the old reducer when both branches query it.
    fn expected_rows(x: &Operands, [pos, neg]: [BranchRows; 2], mask: Option<&Tensor>) -> Tensor {
        let call = |rows: &BranchRows| {
            let mask = mask.map(|mask| {
                let mask = select(mask, 3, &rows.keys);
                if mask.dim(2).unwrap() == 1 {
                    mask
                } else {
                    select(&mask, 2, &rows.queries)
                }
            });
            x.rows(&rows.queries, &rows.keys, mask.as_ref())
        };
        let (pos_out, neg_out) = (call(&pos), call(&neg));
        let row_of = |rows: &BranchRows, out: &Tensor, row: usize| {
            let at = rows.queries.iter().position(|&r| r == row)?;
            Some(out.narrow(2, at, 1).unwrap())
        };
        let parts: Vec<Tensor> = (0..x.q.dim(2).unwrap())
            .map(
                |row| match (row_of(&pos, &pos_out, row), row_of(&neg, &neg_out, row)) {
                    (Some(pos), Some(neg)) => oracle::normalized_attention_guidance_bhsd(
                        &pos,
                        &neg,
                        &config(),
                        AttentionPlan::UNBOUNDED,
                    )
                    .unwrap(),
                    (pos, neg) => flat(&pos.or(neg).unwrap()),
                },
            )
            .collect();
        Tensor::cat(&parts, 1).unwrap()
    }

    #[test]
    fn cross_layout_matches_two_calls_and_reducer() {
        let x = Operands::new(140, 11);
        let expected = expected_rows(
            &x,
            [0..7, 7..11].map(|keys| BranchRows {
                queries: (0..140).collect(),
                keys: keys.collect(),
            }),
            None,
        );
        let layout = NagLayout::cross(140, 7, 4).unwrap();
        let actual = x.guided(&layout, AttnPolicy::dense()).unwrap();
        assert_bits(&flat(&actual), &expected, "cross");
    }

    #[test]
    fn cached_prefix_layout_matches_two_calls_and_reducer() {
        let x = Operands::new(140, 151);
        let expected = expected_rows(
            &x,
            [0..147, 7..151].map(|keys| BranchRows {
                queries: (0..140).collect(),
                keys: keys.collect(),
            }),
            None,
        );
        let layout = NagLayout::cached_prefix(7, 140, 4).unwrap();
        let actual = x.guided(&layout, AttnPolicy::dense()).unwrap();
        assert_bits(&flat(&actual), &expected, "cached prefix");
    }

    #[test]
    fn middle_target_and_split_negative_keys_preserve_row_order() {
        let layout = NagLayout::new(
            [
                NagSpan::negative(2),
                NagSpan::target(3),
                NagSpan::positive(2),
                NagSpan::target(130),
                NagSpan::shared(4),
            ],
            [
                NagSpan::negative(3),
                NagSpan::positive(2),
                NagSpan::shared(4),
                NagSpan::negative(5),
                NagSpan::target(6),
                NagSpan::positive(1),
            ],
        )
        .unwrap();
        let x = Operands::new(141, 21);
        let expected = expected_rows(
            &x,
            [
                BranchRows {
                    queries: (2..141).collect(),
                    keys: rows([3..9, 14..21]),
                },
                BranchRows {
                    queries: rows([0..5, 7..137]),
                    keys: rows([0..3, 5..20]),
                },
            ],
            None,
        );
        let actual = x.guided(&layout, AttnPolicy::dense()).unwrap();
        assert_bits(&flat(&actual), &expected, "split ranges");
    }

    #[test]
    fn packed_mask_slices_key_and_query_axes() {
        let config = config();
        let x = Operands::new(21, 21);
        let nag = AttnNag {
            layout: &krea_layout(5, 4, 9, 3),
            config: &config,
        };
        for mask_rows in [1, 21] {
            let mask = noise(4, [1, 1, mask_rows, 21], DType::F32);
            let branches = [
                BranchRows {
                    queries: (0..18).collect(),
                    keys: (0..18).collect(),
                },
                BranchRows {
                    queries: (9..21).collect(),
                    keys: (5..21).collect(),
                },
            ];
            let expected = expected_rows(&x, branches, Some(&mask));
            let inputs = x.inputs().with_mask(AttnMask::Additive(&mask));
            let actual = AttentionOp::attend(inputs.with_nag(nag), AttnPolicy::dense()).unwrap();
            assert_bits(&flat(&actual), &expected, &format!("{mask_rows} mask rows"));
        }
    }

    #[test]
    fn equal_branches_reproduce_positive_attention() {
        let x = Operands::new(130, 6);
        let twice = |t: &Tensor| Tensor::cat(&[t, t], 2).unwrap();
        let packed = Operands {
            q: x.q.clone(),
            k: twice(&x.k),
            v: twice(&x.v),
        };
        let layout = NagLayout::cross(130, 6, 6).unwrap();
        let guided = packed.guided(&layout, AttnPolicy::dense()).unwrap();
        let ordinary = AttentionOp::attend(x.inputs(), AttnPolicy::dense()).unwrap();
        assert!(max_abs_diff(&guided, &ordinary) < 1e-6);
    }

    #[test]
    fn negative_prompt_changes_only_target_and_negative_rows() {
        let layout = krea_layout(5, 6, 130, 4);
        let x = Operands::new(145, 145);
        let other_prompt = |t: &Tensor, seed| {
            let kept = t.narrow(2, 0, 141).unwrap();
            Tensor::cat(&[kept, noise(seed, [1, HEADS, 4, DIM], DType::F32)], 2).unwrap()
        };
        let other = Operands {
            q: other_prompt(&x.q, 11),
            k: other_prompt(&x.k, 12),
            v: other_prompt(&x.v, 13),
        };
        let first = x.guided(&layout, AttnPolicy::dense()).unwrap();
        let second = other.guided(&layout, AttnPolicy::dense()).unwrap();
        let kept: Vec<usize> = (0..141).collect();
        let ordinary = x.rows(&kept, &kept, None);
        for guided in [&first, &second] {
            assert_bits(
                &guided.narrow(2, 0, 11).unwrap(),
                &ordinary.narrow(2, 0, 11).unwrap(),
                "positive text and references",
            );
        }
        for row in 11..145 {
            let [a, b] = [&first, &second].map(|t| bits(&t.narrow(2, row, 1).unwrap()));
            assert!(a != b, "row {row} ignored the negative prompt");
        }
    }

    /// Two single-channel heads must reduce together. The guided intermediate exceeds the fp16
    /// range, but the normalized result fits both storage dtypes.
    #[test]
    fn half_precision_heads_reduce_together_in_f32() {
        let config = NagConfig {
            negative_prompt: "contrast".into(),
            phi: 4.0,
            tau: 1.0,
            alpha: 1.0,
        };
        let nag = AttnNag {
            layout: &NagLayout::cross(1, 1, 1).unwrap(),
            config: &config,
        };
        for dtype in [DType::F16, DType::BF16] {
            let storage = |values: [f32; 2]| {
                Tensor::from_vec(values.to_vec(), (1, 2, 1, 1), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
            };
            let pos = storage([32768.0, -16384.0]);
            let neg = storage([-32768.0, 0.0]);
            let output = combine(nag, &pos, &neg, AttnPolicy::dense()).unwrap();
            let factor = 49152.0_f32 / (294912.0 + 81920.0);
            let expected = storage([294912.0 * factor, -81920.0 * factor]);
            assert_bits(&output, &expected, &format!("{dtype:?}"));
        }
    }

    #[test]
    fn nag_refuses_unsupported_compositions() {
        let x = Operands::new(12, 12);
        let layout = krea_layout(3, 2, 5, 2);
        let config = config();
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let inputs = x.inputs().with_nag(nag);
        let dense = AttnPolicy::dense();
        assert!(AttentionOp::attend(inputs, dense).is_ok());

        let zeros = |shape: &[usize]| Tensor::zeros(shape, DType::F32, &Device::Cpu).unwrap();
        let (sinks, bias) = (zeros(&[HEADS]), zeros(&[1, HEADS, 12, 12]));
        let mask = zeros(&[1, 1, 1, 12]);
        let pag = AttnPerturbation::PagPrefix { prefix_len: 3 };
        let sliding = AttnMask::SlidingCausal { window: 4 };
        let additive_sliding = AttnMask::AdditiveSliding {
            additive: &mask,
            window: 4,
        };
        let unsupported = [
            ("pag", inputs, dense.with_perturbation(pag)),
            (
                "stg",
                inputs,
                dense.with_perturbation(AttnPerturbation::StgBypass),
            ),
            ("veda", inputs, dense.with_sparse(AttnSparseMode::Veda)),
            ("sol", inputs, dense.with_sparse(AttnSparseMode::SolAttn)),
            (
                "differentiable",
                inputs,
                dense.with_kernel(AttnKernelPreference::Differentiable),
            ),
            ("sinks", inputs.with_sinks(&sinks), dense),
            ("bias", inputs.with_rel_pos_bias(&bias), dense),
            ("causal", inputs.with_mask(AttnMask::Causal), dense),
            ("sliding", inputs.with_mask(sliding), dense),
            (
                "additive sliding",
                inputs.with_mask(additive_sliding),
                dense,
            ),
        ];
        for (case, inputs, policy) in unsupported {
            let result = AttentionOp::attend(inputs, policy);
            assert!(
                matches!(result, Err(CandleError::Unsupported(_))),
                "{case}: {result:?}"
            );
        }
        let training = with_op_mode(OpMode::Composable, || AttentionOp::attend(inputs, dense));
        assert!(matches!(training, Err(CandleError::Unsupported(_))));

        let refusal = |inputs: AttnInputs<'_>| match AttentionOp::attend(inputs, dense) {
            Err(CandleError::Msg(message)) => message,
            other => panic!("expected a message, got {other:?}"),
        };
        let reconfigured = |phi, tau, alpha| {
            let config = NagConfig {
                phi,
                tau,
                alpha,
                ..config.clone()
            };
            refusal(x.inputs().with_nag(AttnNag {
                layout: &layout,
                config: &config,
            }))
        };
        let inactive = "inactive NAG must be resolved before attention";
        assert_eq!(reconfigured(0.0, 2.5, 0.25), inactive);
        assert_eq!(reconfigured(4.0, 2.5, 0.0), inactive);
        assert_ne!(reconfigured(4.0, f32::NAN, 0.25), inactive);

        let short = Operands::new(11, 11);
        let no_batch = x.q.narrow(0, 0, 0).unwrap();
        let rank_3 = flat(&x.q);
        for (q, k, v) in [
            (&short.q, &x.k, &x.v),
            (&x.q, &short.k, &x.v),
            (&x.q, &x.k, &short.v),
            (&no_batch, &no_batch, &no_batch),
            (&rank_3, &x.k, &x.v),
        ] {
            let message = refusal(AttnInputs::new(q, k, v).with_nag(nag));
            assert!(message.starts_with("NAG layout has"), "{message}");
        }
        for shape in [&[1, 1, 1, 11][..], &[1, 1, 11, 12], &[12]] {
            let message = refusal(inputs.with_mask(AttnMask::Additive(&zeros(shape))));
            assert!(message.starts_with("NAG mask must end in"), "{message}");
        }
    }

    /// A DiT built from trainable weights samples outside the composable mode with operands on the
    /// autograd tape. NAG must run there, without a fused kernel.
    #[test]
    fn nag_accepts_tracked_operands_outside_composable_mode() {
        let x = Operands::new(145, 145);
        let layout = krea_layout(5, 6, 130, 4);
        let vars = [&x.q, &x.k, &x.v].map(|t| Var::from_tensor(t).unwrap());
        let [q, k, v] = vars.each_ref().map(|var| var.as_tensor().clone());
        let tracked = Operands { q, k, v };
        assert!(tracked.q.track_op());
        let before = attention_path_counts();
        let guided = tracked.guided(&layout, AttnPolicy::dense()).unwrap();
        let paths = attention_path_counts().since(&before);
        assert_eq!((paths.total(), paths.flash), (2, 0));
        let detached = x.guided(&layout, AttnPolicy::dense()).unwrap();
        assert!(max_abs_diff(&guided, &detached) < 1e-5);
    }

    #[test]
    fn lossy_branch_mismatch_uses_exact_for_both() {
        use AttentionKernel::{Budgeted, Flash, Int8, Sol};
        let budgeted = Budgeted(FlashRefusal::Disabled);
        for (positive, negative) in [(Sol, Flash), (Flash, Int8), (Sol, Int8), (Sol, budgeted)] {
            assert!(needs_exact(positive, negative));
            assert!(needs_exact(negative, positive));
        }
        for kernel in [Sol, Int8, Flash, budgeted] {
            assert!(!needs_exact(kernel, kernel));
        }
        assert!(!needs_exact(Flash, budgeted));
        assert!(!needs_exact(budgeted, Budgeted(FlashRefusal::Masked)));
    }

    #[test]
    fn exact_scope_hides_every_lossy_opt_in() {
        let _int8 = enter_int8_attention(Int8AttentionConfig::default());
        let _sol = enter_sol_attention(SolConfig::top_k(0.5));
        let opted_in = requested_lossy_attention();
        assert!(opted_in.int8.is_some() && opted_in.sol.is_some());
        {
            let _outer = enter_exact_attention();
            drop(enter_exact_attention());
            assert_eq!(requested_lossy_attention(), LossyAttentionOptIns::OFF);
        }
        assert_eq!(requested_lossy_attention(), opted_in);
        let unwound = std::panic::catch_unwind(|| {
            let _scope = enter_exact_attention();
            assert_eq!(requested_lossy_attention(), LossyAttentionOptIns::OFF);
            panic!("unwind through the scope");
        });
        assert!(unwound.is_err());
        assert_eq!(requested_lossy_attention(), opted_in);
    }

    #[test]
    fn nag_cancels_before_work() {
        let x = Operands::new(12, 12);
        let cancel = CancelFlag::new();
        cancel.cancel();
        let policy = AttnPolicy::dense().with_cancel(&cancel);
        let before = attention_path_counts();
        let canceled = x.guided(&krea_layout(3, 2, 5, 2), policy);
        assert!(matches!(canceled, Err(CandleError::Canceled)));
        assert_eq!(attention_path_counts().since(&before).total(), 0);

        // The reduction has its own checkpoints, after both branches are done.
        let nag = AttnNag {
            layout: &NagLayout::cross(12, 1, 1).unwrap(),
            config: &config(),
        };
        let canceled = combine(nag, &x.q, &x.k, policy);
        assert!(matches!(canceled, Err(CandleError::Canceled)));
    }

    #[test]
    fn head_chunk_policy_keeps_fused_launch_whole() {
        let budget = AttentionBudget::from_score_elements(1, false);
        let policy = krea_policy(AttentionPlan::budgeted(budget));
        for kernel in [
            AttentionKernel::Flash,
            AttentionKernel::Sol,
            AttentionKernel::Int8,
        ] {
            assert!(launches_heads_whole(policy, || kernel.is_fused()));
        }
        assert!(!launches_heads_whole(policy, || {
            AttentionKernel::Budgeted(FlashRefusal::NotCuda).is_fused()
        }));
        for chunked in [
            policy.with_head_chunked_r3(2),
            policy.with_kernel(AttnKernelPreference::Materialized),
            policy.with_kernel(AttnKernelPreference::MaterializedF32Scores),
        ] {
            assert!(!launches_heads_whole(chunked, || true));
        }
    }

    /// Off Metal the Metal SDPA request changes nothing: not the kernel, not the chunking, not a
    /// bit of the result, with or without NAG.
    #[test]
    fn metal_sdpa_request_is_inert_off_metal() {
        let config = config();
        let caption = [1.0, 0.0, 1.0, 1.0, 0.0];
        let layout = z_layout(130, 5, 5);
        let x = Operands::new(layout.query_rows(), layout.key_rows());
        let packed = additive(&key_mask(130, &[caption, caption].concat()));
        let masked = x.inputs().with_mask(AttnMask::Additive(&packed));
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        for budget in [usize::MAX, HEADS * 140 * 2] {
            let plan = AttentionPlan::budgeted(attention_budget_from_usize(budget));
            for (policy, case) in [
                (AttnPolicy::dense().with_plan(plan), "query rows"),
                (krea_policy(plan), "heads"),
            ] {
                let requested = policy.with_metal_sdpa(true);
                for (inputs, nag_case) in [(masked, "ordinary"), (masked.with_nag(nag), "nag")] {
                    let case = format!("{case} {nag_case} budget {budget}");
                    assert!(!takes_metal_sdpa(inputs, requested), "{case}");
                    chunk_probe::reset();
                    let plain = AttentionOp::attend(inputs, policy).unwrap();
                    let counts = (
                        chunk_probe::max_chunk_count(),
                        chunk_probe::last_head_chunk_count(),
                    );
                    chunk_probe::reset();
                    let asked = AttentionOp::attend(inputs, requested).unwrap();
                    assert_bits(&asked, &plain, &case);
                    assert_eq!(
                        (
                            chunk_probe::max_chunk_count(),
                            chunk_probe::last_head_chunk_count()
                        ),
                        counts,
                        "{case}"
                    );
                }
            }
        }
    }

    /// Candle's Metal SDPA over one branch's rows, its `[1, K]` 1/0 key mask built afresh.
    #[cfg(feature = "metal")]
    fn metal_branch(q: &Tensor, k: &Tensor, v: &Tensor, key_mask: &Tensor) -> Tensor {
        let (batch, heads, rows, width) = q.dims4().unwrap();
        let mask = additive(key_mask)
            .to_device(q.device())
            .unwrap()
            .broadcast_as((batch, heads, rows, k.dim(2).unwrap()))
            .unwrap();
        AttentionOp::attend_bhsd_metal_sdpa(
            q,
            k,
            v,
            Some(&mask),
            false,
            (1.0 / (width as f64).sqrt()) as f32,
            1.0,
        )
        .unwrap()
    }

    /// Z-Image on Metal with acceleration on: each NAG branch runs Candle's Metal SDPA with its mask
    /// broadcast over every axis, as Z-Image's own `attention_metal` prepared it before SW-7516.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_sdpa_request_runs_both_nag_branches_through_metal_sdpa() {
        // Candle's Metal SDPA takes head widths from 32 up.
        const WIDTH: usize = 64;
        let device = Device::new_metal(0).unwrap();
        let metal = |x: &Tensor| x.to_device(&device).unwrap();
        let config = config();
        let (image, positive, negative) = (130, [1.0, 0.0, 1.0, 1.0, 0.0], [0.0, 1.0, 0.0]);
        let layout = z_layout(image, positive.len(), negative.len());
        let (queries, keys) = (layout.query_rows(), layout.key_rows());
        let q = metal(&noise(1, [1, HEADS, queries, WIDTH], DType::F32));
        let k = metal(&noise(2, [1, HEADS, keys, WIDTH], DType::F32));
        let v = metal(&noise(3, [1, HEADS, keys, WIDTH], DType::F32));
        let packed = metal(&additive(&key_mask(
            image,
            &[&positive[..], &negative[..]].concat(),
        )));
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let policy = AttnPolicy::dense().with_metal_sdpa(true);
        let inputs = AttnInputs::new(&q, &k, &v)
            .with_mask(AttnMask::Additive(&packed))
            .with_nag(nag);
        assert!(takes_metal_sdpa(inputs, policy));
        let before = attention_path_counts();
        let guided = AttentionOp::attend(inputs, policy).unwrap();
        // Metal SDPA is not one of the router's counted kernels.
        assert_eq!(attention_path_counts().since(&before).total(), 0);

        let pos_end = image + positive.len();
        let [pq, pk, pv] = [&q, &k, &v].map(|x| x.narrow(2, 0, pos_end).unwrap());
        let positive_branch = metal_branch(&pq, &pk, &pv, &key_mask(image, &positive));
        let negative_rows = |x: &Tensor| {
            Tensor::cat(
                &[
                    x.narrow(2, 0, image).unwrap(),
                    x.narrow(2, pos_end, negative.len()).unwrap(),
                ],
                2,
            )
            .unwrap()
        };
        let [nq, nk, nv] = [&q, &k, &v].map(negative_rows);
        let negative_branch = metal_branch(&nq, &nk, &nv, &key_mask(image, &negative));
        let expected = combine(nag, &positive_branch, &negative_branch, policy).unwrap();
        assert_bits(&guided, &expected, "metal sdpa branches");
    }

    /// With the caption first, the negative branch's keys are one range that starts after the
    /// positive caption, so its mask is a view that starts past the buffer's first element. Candle's
    /// Metal kernel reads a mask from that first element, so the branch must hand it a fresh copy.
    #[cfg(feature = "metal")]
    #[test]
    fn metal_sdpa_masks_a_text_first_negative_branch_at_its_own_keys() {
        const WIDTH: usize = 64;
        let device = Device::new_metal(0).unwrap();
        let metal = |x: &Tensor| x.to_device(&device).unwrap();
        let config = config();
        let (positive, image, negative) = ([1.0, 1.0, 0.0, 0.0, 0.0], 130, [1.0, 0.0, 0.0]);
        let layout = NagLayout::joint([
            NagSpan::positive(positive.len()),
            NagSpan::target(image),
            NagSpan::negative(negative.len()),
        ])
        .unwrap();
        let (queries, keys) = (layout.query_rows(), layout.key_rows());
        let q = metal(&noise(1, [1, HEADS, queries, WIDTH], DType::F32));
        let k = metal(&noise(2, [1, HEADS, keys, WIDTH], DType::F32));
        let v = metal(&noise(3, [1, HEADS, keys, WIDTH], DType::F32));
        let ones = vec![1f32; image];
        let values = [&positive[..], &ones, &negative[..]].concat();
        let key_values = |values: &[f32]| {
            Tensor::from_vec(values.to_vec(), (1, values.len()), &Device::Cpu).unwrap()
        };
        let packed = metal(&additive(&key_values(&values)));
        let nag = AttnNag {
            layout: &layout,
            config: &config,
        };
        let policy = AttnPolicy::dense().with_metal_sdpa(true);
        let inputs = AttnInputs::new(&q, &k, &v)
            .with_mask(AttnMask::Additive(&packed))
            .with_nag(nag);
        let negative_view = Branch::gather(&layout, NagBranch::Negative, inputs)
            .unwrap()
            .mask
            .unwrap();
        assert_eq!(negative_view.layout().start_offset(), positive.len());
        let guided = AttentionOp::attend(inputs, policy).unwrap();

        let pos_end = positive.len() + image;
        let [pq, pk, pv] = [&q, &k, &v].map(|x| x.narrow(2, 0, pos_end).unwrap());
        let positive_branch = metal_branch(&pq, &pk, &pv, &key_values(&values[..pos_end]));
        let [nq, nk, nv] = [&q, &k, &v].map(|x| {
            x.narrow(2, positive.len(), queries - positive.len())
                .unwrap()
        });
        let negative_branch = metal_branch(&nq, &nk, &nv, &key_values(&values[positive.len()..]));
        let expected = combine(nag, &positive_branch, &negative_branch, policy).unwrap();
        assert_bits(&guided, &expected, "text-first metal sdpa branches");

        // Candle's vector kernel, for eight query rows or fewer, takes no mask.
        let few = q.narrow(2, 0, 8).unwrap();
        let masked = AttnInputs::new(&few, &k, &v).with_mask(AttnMask::Additive(&packed));
        assert!(!takes_metal_sdpa(masked, policy));
        assert!(takes_metal_sdpa(AttnInputs::new(&few, &k, &v), policy));
    }
}
