//! Bounded attention redistribution for native H3 scene protection.

use std::ops::Range;

use gen_core_h3::h3_protection::{H3ProtectionAttentionLayout, H3_PROTECTION_SCORE_ELEMENTS};
use mlx_gen::attention::{
    slice_axis, AttentionBudget, AttentionOp, AttnMask, AttnPolicy, BoundedAttention,
};
use mlx_gen::{Error, Result};
use mlx_rs::ops::{
    add, concatenate_axis, exp, gt, logaddexp, logical_and, multiply, sigmoid, softmax_axis,
    subtract, which,
};
use mlx_rs::{Array, Dtype};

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
    let [batch, heads, seq, _] = q.shape() else {
        return Err(Error::Msg(
            "minimax-h3 protection: expected BHSD attention".into(),
        ));
    };
    if k.shape() != q.shape() || v.shape() != q.shape() || *batch != 1 || *heads <= 0 || *seq <= 0 {
        return Err(Error::Msg(
            "minimax-h3 protection: invalid joint attention shape".into(),
        ));
    }
    let seq_count = *seq as usize;
    let scene = [&layout.front_keys, &layout.trailing_keys];
    let valid = |range: &Range<usize>| !range.is_empty() && range.end <= seq_count;
    if !valid(&layout.queries)
        || !valid(&layout.motion_keys)
        || scene.iter().all(|span| span.is_none())
        || scene.into_iter().flatten().any(|range| !valid(range))
        || !layout.balance.is_finite()
        || layout.balance < 0.0
    {
        return Err(Error::Msg(
            "minimax-h3 protection: invalid selective attention rows".into(),
        ));
    }

    let elements = bounded
        .plan
        .budget
        .max_score_elements()
        .min(H3_PROTECTION_SCORE_ELEMENTS as u64);
    if elements < seq_count as u64 {
        return Err(Error::Unsupported(format!(
            "minimax-h3 protection: attention budget of {elements} scores cannot fit a {seq_count}-key row"
        )));
    }
    let tile_rows = AttentionBudget::from_score_elements(elements, true)
        .query_block_rows(seq_count as u64, layout.queries.len() as u64)
        as usize;

    let dtype = v.dtype();
    let protected_q = narrow(q, 2, &layout.queries)?;
    let mut protected_heads = Vec::with_capacity(*heads as usize);
    for head in 0..*heads {
        let q_h = slice_axis(&protected_q, 1, head, 1)?;
        let k_h = slice_axis(k, 1, head, 1)?
            .as_dtype(Dtype::Float32)?
            .transpose_axes(&[0, 1, 3, 2])?;
        let v_h = slice_axis(v, 1, head, 1)?.as_dtype(Dtype::Float32)?;
        let mut tiles = Vec::with_capacity(layout.queries.len().div_ceil(tile_rows));
        for start in (0..layout.queries.len()).step_by(tile_rows) {
            if bounded.plan.is_cancelled() {
                return Err(Error::Canceled);
            }
            let end = (start + tile_rows).min(layout.queries.len());
            let query = narrow(&q_h, 2, &(start..end))?.as_dtype(Dtype::Float32)?;
            let scores = multiply(&query, Array::from_f32(scale))?.matmul(&k_h)?;
            let tile = redistribute(&scores, &v_h, layout)?.as_dtype(dtype)?;
            mlx_gen::exec_policy::materialize(&tile)?;
            tiles.push(tile);
        }
        let head_output = concatenate_axis(&tiles, 2)?;
        mlx_gen::exec_policy::materialize(&head_output)?;
        protected_heads.push(head_output);
    }
    let protected = concatenate_axis(&protected_heads, 1)?;
    mlx_gen::exec_policy::materialize(&protected)?;
    drop(protected_heads);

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

/// Transfer mass between the two groups. Normalize each group's conditional weights
/// before multiplying by its values, so positive subnormal mass does not amplify a
/// rounded probability-weighted sum or require a reciprocal of that mass.
fn redistribute(
    scores: &Array,
    values: &Array,
    layout: &H3ProtectionAttentionLayout,
) -> Result<Array> {
    let subset = |range: &Range<usize>| -> Result<(Array, Array)> {
        Ok((narrow(scores, 3, range)?, narrow(values, 2, range)?))
    };
    let mut scene = [&layout.front_keys, &layout.trailing_keys]
        .into_iter()
        .flatten();
    let (mut scene_scores, mut scene_values) = subset(
        scene
            .next()
            .ok_or_else(|| Error::Msg("minimax-h3 protection: no scene keys".into()))?,
    )?;
    if let Some(range) = scene.next() {
        let (extra_scores, extra_values) = subset(range)?;
        scene_scores = concatenate_axis(&[scene_scores, extra_scores], 3)?;
        scene_values = concatenate_axis(&[scene_values, extra_values], 2)?;
    }
    let (motion_scores, motion_values) = subset(&layout.motion_keys)?;
    let full_norm = scores.logsumexp_axis(-1, true)?;
    let scene_norm = scene_scores.logsumexp_axis(-1, true)?;
    let motion_norm = motion_scores.logsumexp_axis(-1, true)?;
    let mean_scene = softmax_axis(&scene_scores, -1, true)?.matmul(&scene_values)?;
    let mean_motion = softmax_axis(&motion_scores, -1, true)?.matmul(&motion_values)?;
    let ordinary = softmax_axis(scores, -1, true)?.matmul(values)?;

    // Use the log-normalizers for odds. This retains a positive subnormal scene share
    // even on a device that flushes exp(log_mass) to zero before applying a large balance.
    let log_odds = subtract(&scene_norm, &motion_norm)?;
    let original_share = sigmoid(&log_odds)?;
    let shifted_share = sigmoid(&add(&log_odds, Array::from_f32(layout.balance.ln()))?)?;
    let pool = exp(&subtract(
        &logaddexp(&scene_norm, &motion_norm)?,
        &full_norm,
    )?)?;
    let delta = multiply(&pool, &subtract(&shifted_share, &original_share)?)?;
    let correction = multiply(&delta, &subtract(&mean_scene, &mean_motion)?)?;
    let updated = add(&ordinary, &correction)?;

    // Round-to-nearest FP32 is zero at or below half of the smallest subnormal.
    // Above this threshold either group's share can participate without flooring.
    let log_half_min_subnormal = Array::from_f32(-150.0 * std::f32::consts::LN_2);
    let nonzero_groups = logical_and(
        &gt(&subtract(&scene_norm, &full_norm)?, &log_half_min_subnormal)?,
        &gt(
            &subtract(&motion_norm, &full_norm)?,
            &log_half_min_subnormal,
        )?,
    )?;
    Ok(which(&nonzero_groups, &updated, &ordinary)?)
}
