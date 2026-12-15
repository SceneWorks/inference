//! Normalized Attention Guidance inside [`AttentionOp::attend`]: one packed call becomes attention
//! over the positive and the negative domain plus the shared reducer ([`gen_core::nag`]).
//!
//! Guided rows run in strips of [`NAG_COMBINE_ROWS`] and each strip is materialized, so the lazy
//! graph holds the float32 reduction of one strip at a time. The Candle op attends whole branches
//! instead; strip boundaries select kernels, so neither side may adopt the other's shape.

use std::ops::Range;

use gen_core::nag::{normalized_attention_guidance, AttnNag, NagBranch, NagOps, NagOutput};
use gen_core::NAG_COMBINE_ROWS;
use mlx_rs::ops::{add, concatenate_axis, divide, maximum, minimum, multiply, subtract, sum_axes};
use mlx_rs::{Array, Dtype};

use crate::attention::{
    AttentionOp, AttnInputs, AttnKernelPreference, AttnMask, AttnPerturbation, AttnPolicy,
    AttnSparseMode,
};
use crate::{scalar_1d, slice_axis, Error, Result};

/// Guided attention over packed rows. Returns `[B, H, Sq, Dv]` in packed query order.
pub(crate) fn attend(
    nag: AttnNag<'_>,
    inputs: AttnInputs<'_>,
    policy: AttnPolicy<'_>,
) -> Result<Array> {
    check(nag, &inputs, &policy)?;
    let (b, heads, width) = (
        inputs.q.shape()[0],
        inputs.q.shape()[1],
        inputs.v.shape()[3],
    );
    let positive = Domain::new(&inputs, &nag.layout.key_ranges(NagBranch::Positive))?;
    if nag.layout.query_ranges(NagBranch::Negative).is_empty() {
        // A query window without a guided row ([`NagLayout::query_window`]): every row is the
        // positive result, and the negative branch has nothing to attend.
        return positive.attend(&inputs, 0..nag.layout.query_rows(), policy);
    }
    let negative = Domain::new(&inputs, &nag.layout.key_ranges(NagBranch::Negative))?;

    let mut parts = Vec::new();
    for (output, rows) in nag.layout.outputs() {
        match output {
            NagOutput::Positive => parts.push(positive.attend(&inputs, rows, policy)?),
            NagOutput::Negative => parts.push(negative.attend(&inputs, rows, policy)?),
            NagOutput::Guided => {
                for start in rows.clone().step_by(NAG_COMBINE_ROWS) {
                    let strip = start..rows.end.min(start + NAG_COMBINE_ROWS);
                    let n = strip.len() as i32;
                    // L1 norms run over all heads of a query, so they are flattened together.
                    let flat = |domain: &Domain| -> Result<Array> {
                        Ok(domain
                            .attend(&inputs, strip.clone(), policy)?
                            .transpose_axes(&[0, 2, 1, 3])?
                            .reshape(&[b, n, heads * width])?)
                    };
                    let guided = normalized_attention_guidance(
                        &MlxNagOps,
                        &flat(&positive)?,
                        &flat(&negative)?,
                        &[b as usize, n as usize, (heads * width) as usize],
                        nag.config,
                    )?;
                    crate::exec_policy::materialize(&guided)?;
                    parts.push(
                        guided
                            .reshape(&[b, n, heads, width])?
                            .transpose_axes(&[0, 2, 1, 3])?,
                    );
                }
            }
        }
    }
    Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)?)
}

/// Keys, values and mask columns that one branch sees.
struct Domain {
    k: Array,
    v: Array,
    mask: Option<Array>,
}

impl Domain {
    fn new(inputs: &AttnInputs<'_>, keys: &[Range<usize>]) -> Result<Self> {
        Ok(Self {
            k: gather(inputs.k, 2, keys)?,
            v: gather(inputs.v, 2, keys)?,
            mask: inputs
                .mask
                .as_array()
                .map(|mask| gather(mask, mask.shape().len() as i32 - 1, keys))
                .transpose()?,
        })
    }

    /// Ordinary attention of the packed query `rows` over this domain.
    fn attend(
        &self,
        inputs: &AttnInputs<'_>,
        rows: Range<usize>,
        policy: AttnPolicy<'_>,
    ) -> Result<Array> {
        if policy.is_cancelled() {
            return Err(Error::Canceled);
        }
        let (start, len) = (rows.start as i32, rows.len() as i32);
        let q = slice_axis(inputs.q, 2, start, len)?;
        let mask = self
            .mask
            .as_ref()
            .map(|mask| -> Result<Array> {
                let axis = mask.shape().len() - 2;
                if mask.shape()[axis] == 1 {
                    Ok(mask.clone())
                } else {
                    slice_axis(mask, axis as i32, start, len)
                }
            })
            .transpose()?;
        let mask = match (&mask, inputs.mask) {
            (Some(mask), AttnMask::PerQueryAdditive(_)) => AttnMask::PerQueryAdditive(mask),
            (Some(mask), _) => AttnMask::Additive(mask),
            (None, _) => AttnMask::None,
        };
        AttentionOp::attend(
            AttnInputs::new(&q, &self.k, &self.v).with_mask(mask),
            policy,
        )
    }
}

/// `ranges` of `a` along `axis`, joined in order. A single range stays a view.
fn gather(a: &Array, axis: i32, ranges: &[Range<usize>]) -> Result<Array> {
    let mut parts = ranges
        .iter()
        .map(|range| slice_axis(a, axis, range.start as i32, range.len() as i32))
        .collect::<Result<Vec<_>>>()?;
    if parts.len() == 1 {
        return Ok(parts.remove(0));
    }
    Ok(concatenate_axis(&parts.iter().collect::<Vec<_>>(), axis)?)
}

/// Refuse everything that cannot be split into two ordinary attention calls, before any work.
fn check(nag: AttnNag<'_>, inputs: &AttnInputs<'_>, policy: &AttnPolicy<'_>) -> Result<()> {
    for (present, what) in [
        (
            policy.perturbation != AttnPerturbation::None,
            "a PAG or STG perturbation",
        ),
        (policy.sparse != AttnSparseMode::Dense, "sparse attention"),
        (inputs.sinks.is_some(), "attention sinks"),
        (inputs.rel_pos_bias.is_some(), "a relative-position bias"),
        (
            matches!(
                inputs.mask,
                AttnMask::Causal | AttnMask::SlidingCausal { .. }
            ),
            "a causal mask",
        ),
        (
            crate::op_mode::is_composable_mode()
                || policy.kernel == AttnKernelPreference::Differentiable,
            "differentiable attention",
        ),
    ] {
        if present {
            return Err(Error::Unsupported(format!(
                "NAG cannot be combined with {what}"
            )));
        }
    }

    nag.config
        .validate()
        .map_err(|e| Error::Msg(e.to_string()))?;
    if !nag.config.is_active() {
        return Err(Error::Msg(
            "inactive NAG must be resolved before attention".into(),
        ));
    }

    let (query_rows, key_rows) = (nag.layout.query_rows(), nag.layout.key_rows());
    let fits = |a: &Array, rows: usize| {
        let shape = a.shape();
        shape.len() == 4 && !shape.contains(&0) && shape[2] as usize == rows
    };
    if !fits(inputs.q, query_rows) || !fits(inputs.k, key_rows) || !fits(inputs.v, key_rows) {
        return Err(Error::Msg(format!(
            "NAG layout has {query_rows} query and {key_rows} key rows, got q {:?}, k {:?}, v {:?}",
            inputs.q.shape(),
            inputs.k.shape(),
            inputs.v.shape()
        )));
    }
    if let Some(mask) = inputs.mask.as_array() {
        let fits = matches!(
            mask.shape(),
            [.., q, k] if (*q == 1 || *q as usize == query_rows) && *k as usize == key_rows
        );
        if !fits {
            return Err(Error::Msg(format!(
                "NAG mask must end in [1 or {query_rows}, {key_rows}], got {:?}",
                mask.shape()
            )));
        }
    }
    Ok(())
}

/// Reducer primitives. Guided renders are reproducible bit for bit only with these exact expressions,
/// which are the ones of `mlx_gen::sampler::MlxLatentOps`.
struct MlxNagOps;

fn ge<T>(r: std::result::Result<T, mlx_rs::error::Exception>) -> gen_core::Result<T> {
    r.map_err(|e| Error::from(e).into())
}

impl NagOps for MlxNagOps {
    type Tensor = Array;

    fn shape_matches(&self, x: &Array, shape: &[usize]) -> bool {
        x.shape()
            .iter()
            .map(|&n| n as usize)
            .eq(shape.iter().copied())
    }

    fn float32(&self, x: &Array) -> gen_core::Result<Array> {
        ge(x.as_dtype(Dtype::Float32))
    }

    fn cast_like(&self, x: &Array, like: &Array) -> gen_core::Result<Array> {
        ge(x.as_dtype(like.dtype()))
    }

    fn sub(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(subtract(a, b))
    }

    fn mul(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(multiply(a, b))
    }

    fn div(&self, a: &Array, b: &Array) -> gen_core::Result<Array> {
        ge(divide(a, b))
    }

    fn axpy(&self, a: f32, x: &Array, b: f32, y: &Array) -> gen_core::Result<Array> {
        let sb = ge(scalar_1d(b).as_dtype(y.dtype()))?;
        let by = ge(multiply(y, sb))?;
        if a == 1.0 {
            return ge(add(x, &by));
        }
        let sa = ge(scalar_1d(a).as_dtype(x.dtype()))?;
        let ax = ge(multiply(x, sa))?;
        ge(add(&ax, &by))
    }

    fn clamp_min(&self, x: &Array, s: f32) -> gen_core::Result<Array> {
        ge(maximum(x, scalar_1d(s)))
    }

    fn clamp_max(&self, x: &Array, s: f32) -> gen_core::Result<Array> {
        ge(minimum(x, scalar_1d(s)))
    }

    fn channel_l1(&self, x: &Array, _: &[usize]) -> gen_core::Result<Array> {
        ge(sum_axes(&ge(x.abs())?, &[-1], true))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::attention::{AttentionBudget, AttentionPlan, AttnScale};
    use crate::op_mode::{with_op_mode, OpMode};
    use gen_core::nag::{NagLayout, NagSpan};
    use gen_core::runtime::CancelFlag;
    use gen_core::NagConfig;

    const HEADS: i32 = 2;
    const DIM: i32 = 64;

    /// The per-family NAG code this op replaced, copied from inference `fee979c197`:
    /// `mlx_gen::nag::guided_target`, the private `NagLayout` of mlx-gen-krea and of
    /// mlx-gen-z-image, and the gen-core reducer over `MlxLatentOps`. Receipts are left out.
    mod oracle {
        use super::*;

        const ROWS: i32 = 128;

        fn sdpa_budgeted_bhsd(
            q: &Array,
            k: &Array,
            v: &Array,
            scale: f32,
            plan: AttentionPlan<'_>,
        ) -> Result<Array> {
            AttentionOp::attend_bhsd(
                q,
                k,
                v,
                scale,
                AttnMask::None,
                AttnPolicy::dense().with_plan(plan),
            )
        }

        fn scalar(v: f32) -> Array {
            Array::from_slice(&[v], &[1])
        }

        fn axpy(a: f32, x: &Array, b: f32, y: &Array) -> Result<Array> {
            let sb = scalar(b).as_dtype(y.dtype())?;
            let by = multiply(y, sb)?;
            if a == 1.0 {
                return Ok(add(x, &by)?);
            }
            let sa = scalar(a).as_dtype(x.dtype())?;
            let ax = multiply(x, sa)?;
            Ok(add(&ax, &by)?)
        }

        fn channel_l1(x: &Array) -> Result<Array> {
            Ok(sum_axes(&x.abs()?, &[-1], true)?)
        }

        pub fn reduce(positive: &Array, negative: &Array, config: &NagConfig) -> Result<Array> {
            let pos = positive.as_dtype(Dtype::Float32)?;
            let delta = subtract(&pos, &negative.as_dtype(Dtype::Float32)?)?;
            let guided = axpy(1.0, &pos, config.phi, &delta)?;
            let pos_norm = maximum(&channel_l1(&pos)?, scalar(f32::EPSILON))?;
            let guided_norm = maximum(&channel_l1(&guided)?, scalar(f32::EPSILON))?;
            let ratio = divide(&guided_norm, &pos_norm)?;
            let scale = divide(&minimum(&ratio, scalar(config.tau))?, &ratio)?;
            let normalized = multiply(&guided, &scale)?;
            let result = axpy(config.alpha, &normalized, 1.0 - config.alpha, &pos)?;
            Ok(result.as_dtype(positive.dtype())?)
        }

        fn guided_target(
            q: &Array,
            positive_kv: (&Array, &Array),
            negative_kv: (&Array, &Array),
            scale: f32,
            plan: AttentionPlan<'_>,
            config: &NagConfig,
        ) -> Result<Array> {
            let [b, heads, rows, dim]: [i32; 4] = q.shape().try_into().unwrap();
            let mut outputs = Vec::new();
            for start in (0..rows).step_by(ROWS as usize) {
                let n = (rows - start).min(ROWS);
                let query = slice_axis(q, 2, start, n)?;
                let attend = |(k, v): (&Array, &Array)| -> Result<Array> {
                    Ok(sdpa_budgeted_bhsd(&query, k, v, scale, plan)?
                        .transpose_axes(&[0, 2, 1, 3])?
                        .reshape(&[b, n, heads * dim])?)
                };
                let guided = reduce(&attend(positive_kv)?, &attend(negative_kv)?, config)?;
                crate::exec_policy::materialize(&guided)?;
                outputs.push(
                    guided
                        .reshape(&[b, n, heads, dim])?
                        .transpose_axes(&[0, 2, 1, 3])?,
                );
            }
            Ok(concatenate_axis(&outputs.iter().collect::<Vec<_>>(), 2)?)
        }

        /// Packed rows are [positive text, reference images, target image, negative text].
        pub struct Krea<'a> {
            pub pos_text: i32,
            pub target_start: i32,
            pub target_end: i32,
            pub config: &'a NagConfig,
        }

        impl Krea<'_> {
            pub fn attend(
                self,
                q: &Array,
                k: &Array,
                v: &Array,
                scale: f32,
                plan: AttentionPlan<'_>,
            ) -> Result<Array> {
                let total = q.shape()[2];
                let rows = |a: &Array, start, end| slice_axis(a, 2, start, end - start);
                let pos = (rows(k, 0, self.target_end)?, rows(v, 0, self.target_end)?);
                let neg = (
                    rows(k, self.pos_text, total)?,
                    rows(v, self.pos_text, total)?,
                );
                let prefix = sdpa_budgeted_bhsd(
                    &rows(q, 0, self.target_start)?,
                    &pos.0,
                    &pos.1,
                    scale,
                    plan,
                )?;
                let target = guided_target(
                    &rows(q, self.target_start, self.target_end)?,
                    (&pos.0, &pos.1),
                    (&neg.0, &neg.1),
                    scale,
                    plan,
                    self.config,
                )?;
                let negative = sdpa_budgeted_bhsd(
                    &rows(q, self.target_end, total)?,
                    &neg.0,
                    &neg.1,
                    scale,
                    plan,
                )?;
                Ok(concatenate_axis(&[&prefix, &target, &negative], 2)?)
            }
        }

        /// Packed rows are [real image, learned image padding, positive caption, negative caption].
        pub struct ZImage<'a> {
            pub real: i32,
            pub image: i32,
            pub positive_end: i32,
            pub config: &'a NagConfig,
        }

        impl ZImage<'_> {
            fn negative_kv(&self, a: &Array, pad: Option<&Array>) -> Result<Array> {
                let image = match pad {
                    Some(pad) => concatenate_axis(&[&slice_axis(a, 2, 0, self.real)?, pad], 2)?,
                    None => slice_axis(a, 2, 0, self.image)?,
                };
                Ok(concatenate_axis(
                    &[
                        &image,
                        &slice_axis(a, 2, self.positive_end, a.shape()[2] - self.positive_end)?,
                    ],
                    2,
                )?)
            }

            pub fn attend(
                &self,
                q: &Array,
                k: &Array,
                v: &Array,
                neg_pad_key: Option<&Array>,
                scale: f32,
                plan: AttentionPlan<'_>,
            ) -> Result<Array> {
                let pk = slice_axis(k, 2, 0, self.positive_end)?;
                let pv = slice_axis(v, 2, 0, self.positive_end)?;
                let nk = self.negative_kv(k, neg_pad_key)?;
                let nv = self.negative_kv(v, None)?;
                let target = guided_target(
                    &slice_axis(q, 2, 0, self.real)?,
                    (&pk, &pv),
                    (&nk, &nv),
                    scale,
                    plan,
                    self.config,
                )?;
                let pos = sdpa_budgeted_bhsd(
                    &slice_axis(q, 2, self.real, self.positive_end - self.real)?,
                    &pk,
                    &pv,
                    scale,
                    plan,
                )?;
                let neg = sdpa_budgeted_bhsd(
                    &slice_axis(q, 2, self.positive_end, q.shape()[2] - self.positive_end)?,
                    &nk,
                    &nv,
                    scale,
                    plan,
                )?;
                Ok(concatenate_axis(&[&target, &pos, &neg], 2)?)
            }
        }
    }

    fn config() -> NagConfig {
        NagConfig {
            negative_prompt: "blur".into(),
            ..Default::default()
        }
    }

    /// Uniform values in [-1, 1), different in every row.
    fn noise(shape: &[i32], seed: u32) -> Array {
        let mut state = seed;
        let data: Vec<f32> = (0..shape.iter().product::<i32>())
            .map(|_| {
                state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
                (state >> 8) as f32 / (1u32 << 23) as f32 - 1.0
            })
            .collect();
        Array::from_slice(&data, shape)
    }

    fn qkv(query_rows: usize, key_rows: usize) -> [Array; 3] {
        [(query_rows, 1), (key_rows, 2), (key_rows, 3)]
            .map(|(rows, seed)| noise(&[1, HEADS, rows as i32, DIM], seed))
    }

    /// Dtype, shape and raw bits. Widening a half float to float32 is exact.
    fn bits(a: &Array) -> (Dtype, Vec<i32>, Vec<u32>) {
        let flat = a.reshape(&[-1]).unwrap().as_dtype(Dtype::Float32).unwrap();
        (
            a.dtype(),
            a.shape().to_vec(),
            flat.as_slice::<f32>().iter().map(|x| x.to_bits()).collect(),
        )
    }

    fn max_diff(a: &Array, b: &Array) -> f32 {
        let (a, b) = (bits(a), bits(b));
        assert_eq!((&a.0, &a.1), (&b.0, &b.1));
        a.2.iter()
            .zip(&b.2)
            .map(|(x, y)| (f32::from_bits(*x) - f32::from_bits(*y)).abs())
            .fold(0.0, f32::max)
    }

    fn rows(a: &Array, start: i32, end: i32) -> Array {
        slice_axis(a, 2, start, end - start).unwrap()
    }

    /// The packed call written out with literal row numbers: one attention call per run of `runs`
    /// and the old reducer. Runs must fit one strip.
    fn by_hand(
        inputs: AttnInputs<'_>,
        policy: AttnPolicy<'_>,
        runs: &[(NagOutput, Range<i32>)],
        positive_keys: &[i32],
        negative_keys: &[i32],
    ) -> Array {
        let take = |a: &Array, axis: i32, index: &[i32]| {
            let index = Array::from_slice(index, &[index.len() as i32]);
            a.take_axis(index, axis).unwrap()
        };
        let mut parts = Vec::new();
        for (output, run) in runs {
            let run: Vec<i32> = run.clone().collect();
            let attend = |keys: &[i32]| {
                let mask = inputs.mask.as_array().map(|mask| {
                    let mask = take(mask, 3, keys);
                    if mask.shape()[2] == 1 {
                        mask
                    } else {
                        take(&mask, 2, &run)
                    }
                });
                let (q, k, v) = (
                    take(inputs.q, 2, &run),
                    take(inputs.k, 2, keys),
                    take(inputs.v, 2, keys),
                );
                AttentionOp::attend(
                    AttnInputs::new(&q, &k, &v)
                        .with_mask(mask.as_ref().map_or(AttnMask::None, AttnMask::Additive)),
                    policy,
                )
                .unwrap()
            };
            parts.push(match output {
                NagOutput::Positive => attend(positive_keys),
                NagOutput::Negative => attend(negative_keys),
                NagOutput::Guided => {
                    let positive = attend(positive_keys);
                    let shape = positive.shape().to_vec();
                    let (n, heads, width) = (shape[2], shape[1], shape[3]);
                    let flat = |a: &Array| {
                        a.transpose_axes(&[0, 2, 1, 3])
                            .unwrap()
                            .reshape(&[shape[0], n, heads * width])
                            .unwrap()
                    };
                    oracle::reduce(&flat(&positive), &flat(&attend(negative_keys)), &config())
                        .unwrap()
                        .reshape(&[shape[0], n, heads, width])
                        .unwrap()
                        .transpose_axes(&[0, 2, 1, 3])
                        .unwrap()
                }
            });
        }
        concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2).unwrap()
    }

    fn guided(inputs: AttnInputs<'_>, layout: &NagLayout, policy: AttnPolicy<'_>) -> Array {
        let config = config();
        AttentionOp::attend(
            inputs.with_nag(AttnNag {
                layout,
                config: &config,
            }),
            policy,
        )
        .unwrap()
    }

    /// Unbounded, and a budget that cuts query chunks inside one strip.
    fn plans(key_rows: usize) -> [AttentionPlan<'static>; 2] {
        let elements = (HEADS as usize * key_rows * 50) as u64;
        [
            AttentionPlan::UNBOUNDED,
            AttentionPlan::budgeted(AttentionBudget::from_score_elements(elements, true)),
        ]
    }

    #[test]
    fn krea_layout_matches_old_algorithm_bitwise() {
        let (positive, negative) = (13, 6);
        let scale = (DIM as f32).powf(-0.5);
        for target in [1, 127, 128, 129, 300] {
            for references in [0, 2 * 9] {
                let layout = NagLayout::joint([
                    NagSpan::positive(positive),
                    NagSpan::shared(references),
                    NagSpan::target(target),
                    NagSpan::negative(negative),
                ])
                .unwrap();
                let [q, k, v] = qkv(layout.query_rows(), layout.key_rows());
                for plan in plans(layout.key_rows()) {
                    let config = config();
                    let target_start = (positive + references) as i32;
                    let old = oracle::Krea {
                        pos_text: positive as i32,
                        target_start,
                        target_end: target_start + target as i32,
                        config: &config,
                    }
                    .attend(&q, &k, &v, scale, plan)
                    .unwrap();
                    let policy = AttnPolicy::dense()
                        .with_plan(plan)
                        .with_scale(AttnScale::Explicit(scale));
                    let new = guided(AttnInputs::new(&q, &k, &v), &layout, policy);
                    let case = format!("target {target}, references {references}, {plan:?}");
                    assert!(bits(&new) == bits(&old), "{case}");

                    let swapped = NagLayout::joint([
                        NagSpan::negative(positive),
                        NagSpan::shared(references),
                        NagSpan::target(target),
                        NagSpan::positive(negative),
                    ])
                    .unwrap();
                    let swapped = guided(AttnInputs::new(&q, &k, &v), &swapped, policy);
                    assert!(bits(&swapped) != bits(&old), "swapped prompts: {case}");
                }
            }
        }
    }

    #[test]
    fn z_image_layout_matches_old_algorithm_bitwise() {
        let (positive, negative) = (32, 64);
        for target in [1, 127, 128, 129, 300] {
            for pad in [0, 7] {
                let layout = NagLayout::joint([
                    NagSpan::target(target),
                    NagSpan::shared(pad),
                    NagSpan::positive(positive),
                    NagSpan::negative(negative),
                ])
                .unwrap();
                let [q, k, v] = qkv(layout.query_rows(), layout.key_rows());
                for plan in plans(layout.key_rows()) {
                    let config = config();
                    let scale = (DIM as f32).powf(-0.5);
                    let image = (target + pad) as i32;
                    let old = oracle::ZImage {
                        real: target as i32,
                        image,
                        positive_end: image + positive as i32,
                        config: &config,
                    }
                    .attend(&q, &k, &v, None, scale, plan)
                    .unwrap();
                    let policy = AttnPolicy::dense()
                        .with_plan(plan)
                        .with_scale(AttnScale::Explicit(scale));
                    let new = guided(AttnInputs::new(&q, &k, &v), &layout, policy);
                    let case = format!("target {target}, pad {pad}, {plan:?}");
                    assert!(bits(&new) == bits(&old), "{case}");
                }
            }
        }
    }

    #[test]
    fn distinct_pad_keys_match_old_z_image_bitwise() {
        let (real, pad, positive, negative) = (130, 7, 32, 64);
        let positive_end = (real + pad + positive) as i32;
        let total = real + pad + positive + negative;
        let [q, k, v] = qkv(total, total);
        let pad_key = noise(&[1, HEADS, pad as i32, DIM], 9);
        let config = config();
        let scale = (DIM as f32).powf(-0.5);
        let old = |pad_key: Option<&Array>| {
            oracle::ZImage {
                real: real as i32,
                image: (real + pad) as i32,
                positive_end,
                config: &config,
            }
            .attend(&q, &k, &v, pad_key, scale, AttentionPlan::UNBOUNDED)
            .unwrap()
        };

        let layout = NagLayout::new(
            [
                NagSpan::target(real),
                NagSpan::positive(pad + positive),
                NagSpan::negative(negative),
            ],
            [
                NagSpan::target(real),
                NagSpan::positive(pad + positive),
                NagSpan::negative(pad + negative),
            ],
        )
        .unwrap();
        let insert = |a: &Array, pad: &Array| {
            concatenate_axis(
                &[
                    &rows(a, 0, positive_end),
                    pad,
                    &rows(a, positive_end, total as i32),
                ],
                2,
            )
            .unwrap()
        };
        let packed_k = insert(&k, &pad_key);
        let packed_v = insert(&v, &rows(&v, real as i32, (real + pad) as i32));
        let new = guided(
            AttnInputs::new(&q, &packed_k, &packed_v),
            &layout,
            AttnPolicy::dense().with_scale(AttnScale::Explicit(scale)),
        );
        assert!(bits(&new) == bits(&old(Some(&pad_key))));
        assert!(
            bits(&new) != bits(&old(None)),
            "the negative branch must read its own pad keys"
        );
    }

    #[test]
    fn packed_mask_slices_key_and_query_axes() {
        let layout = NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::shared(5),
            NagSpan::target(7),
            NagSpan::negative(2),
        ])
        .unwrap();
        let runs = [
            (NagOutput::Positive, 0..8),
            (NagOutput::Guided, 8..15),
            (NagOutput::Negative, 15..17),
        ];
        let positive: Vec<i32> = (0..15).collect();
        let negative: Vec<i32> = (3..17).collect();
        let [q, k, v] = qkv(17, 17);
        let unmasked = guided(AttnInputs::new(&q, &k, &v), &layout, AttnPolicy::dense());
        for mask_rows in [1, 17] {
            let mask = noise(&[1, 1, mask_rows, 17], 5);
            for mask in [AttnMask::Additive(&mask), AttnMask::PerQueryAdditive(&mask)] {
                let inputs = AttnInputs::new(&q, &k, &v).with_mask(mask);
                let new = guided(inputs, &layout, AttnPolicy::dense());
                let expected = by_hand(inputs, AttnPolicy::dense(), &runs, &positive, &negative);
                assert!(bits(&new) == bits(&expected), "{mask_rows} mask rows");
                assert!(bits(&new) != bits(&unmasked));
            }
        }
    }

    #[test]
    fn cross_layout_matches_two_calls_and_reducer() {
        // Grouped key heads, and values wider than queries.
        let q = noise(&[2, 4, 7, 64], 1);
        let k = noise(&[2, 2, 5, 64], 2);
        let v = noise(&[2, 2, 5, 96], 3);
        let layout = NagLayout::cross(7, 3, 2).unwrap();
        let inputs = AttnInputs::new(&q, &k, &v);
        let new = guided(inputs, &layout, AttnPolicy::dense());
        assert_eq!(new.shape(), &[2, 4, 7, 96]);
        let runs = [(NagOutput::Guided, 0..7)];
        let expected = by_hand(inputs, AttnPolicy::dense(), &runs, &[0, 1, 2], &[3, 4]);
        assert!(bits(&new) == bits(&expected));
    }

    /// SW-7522: a query block of a chunked cross-attention is one window of the declared layout.
    /// A window without a guided row is the positive branch alone, bit for bit, and a window with
    /// guided rows is the two calls and the reducer over that window.
    #[test]
    fn query_windows_of_a_cross_layout_match_two_calls_and_reducer() {
        let layout = NagLayout::new(
            [NagSpan::shared(6), NagSpan::target(5), NagSpan::shared(3)],
            [NagSpan::positive(4), NagSpan::negative(3)],
        )
        .unwrap();
        let [q, k, v] = qkv(14, 7);
        let window = |start: i32, len: i32| {
            let q = slice_axis(&q, 2, start, len).unwrap();
            let window = layout.query_window(start as usize, len as usize).unwrap();
            (
                guided(AttnInputs::new(&q, &k, &v), &window, AttnPolicy::dense()),
                q,
            )
        };
        let (reference, reference_q) = window(0, 6);
        let plain = by_hand(
            AttnInputs::new(&reference_q, &k, &v),
            AttnPolicy::dense(),
            &[(NagOutput::Positive, 0..6)],
            &[0, 1, 2, 3],
            &[4, 5, 6],
        );
        assert!(bits(&reference) == bits(&plain));
        let (mixed, mixed_q) = window(4, 5);
        let expected = by_hand(
            AttnInputs::new(&mixed_q, &k, &v),
            AttnPolicy::dense(),
            &[(NagOutput::Positive, 0..2), (NagOutput::Guided, 2..5)],
            &[0, 1, 2, 3],
            &[4, 5, 6],
        );
        assert!(bits(&mixed) == bits(&expected));
    }

    #[test]
    fn cached_prefix_layout_matches_two_calls_and_reducer() {
        let [q, k, v] = qkv(7, 12);
        let layout = NagLayout::cached_prefix(3, 7, 2).unwrap();
        let inputs = AttnInputs::new(&q, &k, &v);
        let new = guided(inputs, &layout, AttnPolicy::dense());
        let runs = [(NagOutput::Guided, 0..7)];
        let positive: Vec<i32> = (0..10).collect();
        let negative: Vec<i32> = (3..12).collect();
        let expected = by_hand(inputs, AttnPolicy::dense(), &runs, &positive, &negative);
        assert!(bits(&new) == bits(&expected));
    }

    #[test]
    fn middle_target_and_split_negative_keys_preserve_row_order() {
        let [q, k, v] = qkv(13, 13);
        let layout = NagLayout::joint([
            NagSpan::target(2),
            NagSpan::negative(1),
            NagSpan::target(5),
            NagSpan::positive(3),
            NagSpan::negative(2),
        ])
        .unwrap();
        let inputs = AttnInputs::new(&q, &k, &v);
        let new = guided(inputs, &layout, AttnPolicy::dense());
        let runs = [
            (NagOutput::Guided, 0..2),
            (NagOutput::Negative, 2..3),
            (NagOutput::Guided, 3..8),
            (NagOutput::Positive, 8..11),
            (NagOutput::Negative, 11..13),
        ];
        let positive = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10];
        let negative = [0, 1, 2, 3, 4, 5, 6, 7, 11, 12];
        let expected = by_hand(inputs, AttnPolicy::dense(), &runs, &positive, &negative);
        assert!(bits(&new) == bits(&expected));
    }

    #[test]
    fn equal_branches_reproduce_positive_attention() {
        let [q, k, v] = qkv(7, 4);
        let twice = |a: &Array| concatenate_axis(&[a, a], 2).unwrap();
        let (kk, vv) = (twice(&k), twice(&v));
        let layout = NagLayout::cross(7, 4, 4).unwrap();
        let new = guided(AttnInputs::new(&q, &kk, &vv), &layout, AttnPolicy::dense());
        let plain = AttentionOp::attend(AttnInputs::new(&q, &k, &v), AttnPolicy::dense()).unwrap();
        assert!(max_diff(&new, &plain) <= 1e-6);
    }

    #[test]
    fn negative_prompt_changes_only_target_and_negative_rows() {
        let layout = NagLayout::joint([
            NagSpan::positive(3),
            NagSpan::shared(5),
            NagSpan::target(7),
            NagSpan::negative(2),
        ])
        .unwrap();
        let [q, k, v] = qkv(17, 17);
        let other = noise(&[1, HEADS, 2, DIM], 7);
        let other_k = concatenate_axis(&[&rows(&k, 0, 15), &other], 2).unwrap();
        let run = |k: &Array| guided(AttnInputs::new(&q, k, &v), &layout, AttnPolicy::dense());
        let (first, second) = (run(&k), run(&other_k));
        let plain = AttentionOp::attend(
            AttnInputs::new(&rows(&q, 0, 8), &rows(&k, 0, 15), &rows(&v, 0, 15)),
            AttnPolicy::dense(),
        )
        .unwrap();
        for out in [&first, &second] {
            assert!(bits(&rows(out, 0, 8)) == bits(&plain));
        }
        for (start, end) in [(8, 15), (15, 17)] {
            let change = max_diff(&rows(&first, start, end), &rows(&second, start, end));
            assert!(change > 1e-3, "rows {start}..{end}: {change}");
        }
    }

    #[test]
    fn half_precision_heads_reduce_together_in_f32() {
        let layout = NagLayout::cross(7, 3, 2).unwrap();
        for dtype in [Dtype::Float16, Dtype::Bfloat16] {
            let [q, k, v] = qkv(7, 5).map(|a| a.as_dtype(dtype).unwrap());
            let inputs = AttnInputs::new(&q, &k, &v);
            let new = guided(inputs, &layout, AttnPolicy::dense());
            assert_eq!(new.dtype(), dtype);
            let runs = [(NagOutput::Guided, 0..7)];
            let expected = by_hand(inputs, AttnPolicy::dense(), &runs, &[0, 1, 2], &[3, 4]);
            assert!(bits(&new) == bits(&expected), "{dtype:?}");

            // Reducing each head by its own L1 norms is a different result.
            let per_head: Vec<Array> = (0..HEADS)
                .map(|head| {
                    let head = [&q, &k, &v].map(|a| slice_axis(a, 1, head, 1).unwrap());
                    let inputs = AttnInputs::new(&head[0], &head[1], &head[2]);
                    guided(inputs, &layout, AttnPolicy::dense())
                })
                .collect();
            let per_head = concatenate_axis(&per_head.iter().collect::<Vec<_>>(), 1).unwrap();
            assert!(bits(&new) != bits(&per_head), "{dtype:?}");
        }
    }

    #[test]
    fn nag_refuses_unsupported_compositions() {
        let layout = NagLayout::cross(7, 3, 2).unwrap();
        let [q, k, v] = qkv(7, 5);
        let inputs = AttnInputs::new(&q, &k, &v);
        let dense = AttnPolicy::dense();
        let attend_with = |inputs: AttnInputs<'_>, config: &NagConfig, policy: AttnPolicy<'_>| {
            let nag = AttnNag {
                layout: &layout,
                config,
            };
            AttentionOp::attend(inputs.with_nag(nag), policy)
        };
        let attend =
            |inputs: AttnInputs<'_>, policy: AttnPolicy<'_>| attend_with(inputs, &config(), policy);
        assert!(attend(inputs, dense).is_ok());

        for policy in [
            dense.with_perturbation(AttnPerturbation::StgBypass),
            dense.with_perturbation(AttnPerturbation::PagPrefix { prefix_len: 2 }),
            dense.with_sparse(AttnSparseMode::Veda),
            dense.with_sparse(AttnSparseMode::SolAttn),
            dense.with_kernel(AttnKernelPreference::Differentiable),
        ] {
            let result = attend(inputs, policy);
            assert!(matches!(result, Err(Error::Unsupported(_))), "{policy:?}");
        }
        let sinks = noise(&[HEADS], 4);
        let bias = noise(&[1, HEADS, 7, 5], 5);
        for refused in [
            inputs.with_sinks(&sinks),
            inputs.with_rel_pos_bias(&bias),
            inputs.with_mask(AttnMask::Causal),
            inputs.with_mask(AttnMask::SlidingCausal { window: 3 }),
        ] {
            let result = attend(refused, dense);
            assert!(matches!(result, Err(Error::Unsupported(_))), "{refused:?}");
        }
        let composable = with_op_mode(OpMode::Composable, || attend(inputs, dense));
        assert!(matches!(composable, Err(Error::Unsupported(_))));

        let inactive = NagConfig {
            phi: 0.0,
            ..config()
        };
        match attend_with(inputs, &inactive, dense) {
            Err(Error::Msg(text)) => {
                assert_eq!(text, "inactive NAG must be resolved before attention")
            }
            other => panic!("{other:?}"),
        }
        let invalid = NagConfig {
            phi: f32::NAN,
            ..config()
        };
        assert!(matches!(
            attend_with(inputs, &invalid, dense),
            Err(Error::Msg(_))
        ));

        let [short_q, short_k, short_v] = qkv(6, 4);
        let rank_3 = q.reshape(&[HEADS, 7, DIM]).unwrap();
        let no_batch = Array::zeros::<f32>(&[0, HEADS, 7, DIM]).unwrap();
        for wrong in [
            AttnInputs::new(&short_q, &k, &v),
            AttnInputs::new(&q, &short_k, &v),
            AttnInputs::new(&q, &k, &short_v),
            AttnInputs::new(&rank_3, &k, &v),
            AttnInputs::new(&no_batch, &k, &v),
        ] {
            let result = attend(wrong, dense);
            assert!(matches!(result, Err(Error::Msg(_))), "{wrong:?}");
        }
        for shape in [&[1, 1, 1, 4][..], &[1, 1, 6, 5], &[1, 1, 1, 1], &[5]] {
            let mask = noise(shape, 6);
            let result = attend(inputs.with_mask(AttnMask::Additive(&mask)), dense);
            assert!(matches!(result, Err(Error::Msg(_))), "mask {shape:?}");
        }
    }

    #[test]
    fn nag_cancels_before_work() {
        let layout = NagLayout::cross(7, 3, 2).unwrap();
        let [q, k, v] = qkv(7, 5);
        let config = config();
        let cancel = CancelFlag::new();
        cancel.cancel();
        let result = AttentionOp::attend(
            AttnInputs::new(&q, &k, &v).with_nag(AttnNag {
                layout: &layout,
                config: &config,
            }),
            AttnPolicy::dense().with_cancel(&cancel),
        );
        assert!(matches!(result, Err(Error::Canceled)));
    }
}
