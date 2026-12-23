//! Global Glimmer INT4 attention. Visit each packed key tile in absolute
//! order and merge its unnormalized probabilities into FP32 row sums.
use super::{ContiguousKvCache, GlimmerPackedKv, PackedAttentionMask};
use crate::error::{Error, Result};
use core_llm::glimmer::{int4::KV_TILE, HEAD_DIM, KV_HEADS, NUM_HEADS};
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy as _};
use mlx_rs::{
    ops::{concatenate_axis, exp, indexing::TryIndexOp, matmul, maximum, r#where},
    Array, Dtype,
};

fn validate_mask(
    kind: PackedAttentionMask,
    mask: Option<&[i32]>,
    batch: i32,
    queries: i32,
    end: i32,
) -> Result<()> {
    match (kind, mask) {
        (PackedAttentionMask::Causal, None) => Ok(()),
        (PackedAttentionMask::Additive, Some([b, 1, q, k]))
            if (*b == batch || *b == 1) && (*q == queries || *q == 1) && *k == end =>
        {
            Ok(())
        }
        _ => Err(Error::Unsupported(
            "Glimmer global KV requires a causal or matching additive mask".into(),
        )),
    }
}

impl ContiguousKvCache {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn glimmer_attention(
        &mut self,
        layer: usize,
        q: &Array,
        k: &Array,
        v: &Array,
        kind: PackedAttentionMask,
        additive: Option<&Array>,
        scale: f32,
        shared: bool,
    ) -> Result<Option<Array>> {
        if !self.glimmer_global(layer) {
            return Ok(None);
        }
        self.check_glimmer_pair(layer, k, v)?;
        let (batch, queries) = (k.shape()[0], k.shape()[2]);
        if shared
            || !scale.is_finite()
            || scale <= 0.
            || q.dtype() != Dtype::Bfloat16
            || q.shape() != [batch, NUM_HEADS as i32, queries, HEAD_DIM as i32]
            || additive.is_some_and(|m| !matches!(m.dtype(), Dtype::Bfloat16 | Dtype::Float32))
        {
            return Err(Error::Config(
                "invalid Glimmer global attention operands".into(),
            ));
        }
        let start = self.layers[layer].as_ref().map_or(0, |slot| slot.offset);
        validate_mask(
            kind,
            additive.map(|m| m.shape()),
            batch,
            queries,
            start + queries,
        )?;
        crate::decode::cancel::check_prefill()?;
        let rows = self.append_glimmer_global(layer, k, v)?;
        rows.attend(q, start, additive, scale).map(Some)
    }
}

impl GlimmerPackedKv {
    fn attend(&self, q: &Array, offset: i32, mask: Option<&Array>, scale: f32) -> Result<Array> {
        let (batch, heads, n, d) = (q.shape()[0], q.shape()[1], q.shape()[2], q.shape()[3]);
        let groups = KV_HEADS as i32;
        let fp = Dtype::Float32;
        let scale = Array::from_f32(scale);
        let blocked = Array::from_f32(f32::NEG_INFINITY);
        let mut output = Vec::new();
        for left in (0..n).step_by(KV_TILE) {
            let right = (left + KV_TILE as i32).min(n);
            let count = right - left;
            let folded = [batch, groups, (heads / groups) * count, d];
            let query = q
                .try_index((.., .., left..right, ..))?
                .reshape(&folded)?
                .as_dtype(fp)?;
            let positions = Array::arange::<i32, i32>(offset + left, offset + right, None)?
                .reshape(&[count, 1])?;
            // A left-padded query can encounter entire masked tiles before
            // its first visible key. Keep its running maximum finite until then.
            let mut peak = Array::from_f32(f32::MIN);
            let mut mass = Array::from_f32(0.);
            let mut numerator = Array::from_f32(0.);
            for first in (0..offset + right).step_by(KV_TILE) {
                crate::decode::cancel::check_prefill()?;
                let end = (first + KV_TILE as i32).min(offset + right);
                let cols = end - first;
                let (k, v) = self.decode_tile(first as usize..end as usize)?;
                let kt = k.transpose_axes(&[0, 1, 3, 2])?.as_dtype(fp)?;
                let mut scores = matmul(&query, &kt)?
                    .multiply(&scale)?
                    .reshape(&[batch, heads, count, cols])?;
                if let Some(a) = mask {
                    let rows = if a.shape()[2] == 1 { 0..1 } else { left..right };
                    scores = scores.add(a.try_index((.., .., rows, first..end))?.as_dtype(fp)?)?;
                }
                if end > offset + left + 1 {
                    let keys = Array::arange::<i32, i32>(first, end, None)?;
                    scores = r#where(&positions.lt(&keys)?, &blocked, &scores)?;
                }
                let next = maximum(&peak, scores.max_axis(-1, true)?)?;
                let correction = exp(peak.subtract(&next)?)?;
                let weights = exp(scores.subtract(&next)?)?;
                mass = mass
                    .multiply(&correction)?
                    .add(weights.sum_axis(-1, true)?)?;
                let weighted = matmul(
                    weights.reshape(&[batch, groups, (heads / groups) * count, cols])?,
                    v.as_dtype(fp)?,
                )?;
                numerator = numerator
                    .multiply(&correction)?
                    .add(weighted.reshape(&[batch, heads, count, d])?)?;
                peak = next;
                // Break the lazy graph before visiting another decoded tile.
                MlxExecPolicy::new().materialize_all([&peak, &mass, &numerator])?;
            }
            let result = numerator.divide(mass)?.as_dtype(q.dtype())?;
            MlxExecPolicy::new().materialize_all([&result])?;
            output.push(result);
        }
        Ok(concatenate_axis(&output, 2)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn global_masks_require_absolute_key_extent_and_broadcastable_padding() {
        use PackedAttentionMask::*;
        for shape in [&[2, 1, 1, 257][..], &[1, 1, 4, 257]] {
            validate_mask(Additive, Some(shape), 2, 4, 257).unwrap();
        }
        for shape in [
            &[2, 1, 1, 256][..],
            &[2, 1, 3, 257],
            &[2, 2, 4, 257],
            &[3, 1, 4, 257],
        ] {
            assert!(validate_mask(Additive, Some(shape), 2, 4, 257).is_err());
        }
        assert!(validate_mask(Causal, Option::None, 1, 1, 1).is_ok());
        for m in [Additive, SlidingWindow(2048), PackedAttentionMask::None] {
            assert!(validate_mask(m, Option::None, 1, 1, 1).is_err());
        }
    }
}
