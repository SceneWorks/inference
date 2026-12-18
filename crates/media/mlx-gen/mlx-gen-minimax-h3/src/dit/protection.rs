//! Bounded attention redistribution for native H3 scene protection.

use std::ops::Range;

use gen_core_h3::h3_protection::{H3ProtectionAttentionLayout, H3_PROTECTION_SCORE_ELEMENTS};
use mlx_gen::attention::{
    slice_axis, AttentionBudget, AttentionOp, AttnMask, AttnPolicy, BoundedAttention,
};
use mlx_gen::{Error, Result};
use mlx_rs::ops::concatenate_axis;
use mlx_rs::Array;

/// Only the requested video queries use explicit FP32 probability arithmetic. The other query
/// spans still run the normal fused attention over all keys. The score tile has one head and is
/// materialized before the next tile. There is no full sequence-squared allocation.
pub fn attend(
    q: &Array,
    k: &Array,
    v: &Array,
    scale: f32,
    layout: &H3ProtectionAttentionLayout,
    bounded: BoundedAttention<'_>,
) -> Result<Array> {
    let fused_policy = AttnPolicy::dense()
        .with_plan(bounded.plan)
        .with_chunk_axis(bounded.axis);
    if layout.balance == 1.0 {
        return AttentionOp::attend_bhsd(q, k, v, scale, AttnMask::None, fused_policy);
    }
    let [_, _, seq, _] = q.shape() else {
        return Err(Error::Msg(
            "minimax-h3 protection: expected BHSD attention".into(),
        ));
    };
    let seq_count = *seq as usize;
    if layout.queries.is_empty() || layout.queries.end > seq_count {
        return Err(Error::Msg(
            "minimax-h3 protection: invalid selective attention queries".into(),
        ));
    }
    let elements = bounded
        .plan
        .budget
        .max_score_elements()
        .min(H3_PROTECTION_SCORE_ELEMENTS as u64);
    let mut plan = bounded.plan;
    plan.budget = AttentionBudget::from_score_elements(elements, true);
    let receiver_keys: Vec<_> = layout
        .front_keys
        .iter()
        .chain(&layout.trailing_keys)
        .cloned()
        .collect();
    let protected = AttentionOp::attend_partitioned_balance_bhsd(
        &narrow(q, 2, &layout.queries)?,
        k,
        v,
        scale,
        &receiver_keys,
        layout.motion_keys.clone(),
        layout.balance,
        plan,
    )?;

    let mut result = Vec::with_capacity(3);
    let unaffected = |rows: Range<usize>| {
        AttentionOp::attend_bhsd(
            &narrow(q, 2, &rows)?,
            k,
            v,
            scale,
            AttnMask::None,
            fused_policy,
        )
    };
    if layout.queries.start != 0 {
        result.push(unaffected(0..layout.queries.start)?);
    }
    result.push(protected);
    if layout.queries.end != seq_count {
        result.push(unaffected(layout.queries.end..seq_count)?);
    }
    Ok(concatenate_axis(&result, 2)?)
}

fn narrow(array: &Array, axis: i32, range: &Range<usize>) -> Result<Array> {
    slice_axis(array, axis, range.start as i32, range.len() as i32)
}
