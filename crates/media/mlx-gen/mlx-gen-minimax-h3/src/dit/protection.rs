//! Bounded attention redistribution for native H3 scene protection.

use std::ops::Range;

use gen_core_h3::h3_protection::{H3ProtectionAttentionLayout, H3_PROTECTION_SCORE_ELEMENTS};
use mlx_gen::attention::{
    slice_axis, AttentionBudget, AttentionOp, AttnMask, AttnPolicy, BoundedAttention,
};
use mlx_gen::{Error, Result};
use mlx_rs::ops::{
    add, concatenate_axis, divide, greater, logical_and, maximum, multiply, softmax_axis, subtract,
    which,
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

/// Stable sum of probability-weighted values. Using the weighted sums directly avoids
/// dividing by the mass of an individual group that may underflow to zero.
fn redistribute(
    scores: &Array,
    values: &Array,
    layout: &H3ProtectionAttentionLayout,
) -> Result<Array> {
    let probs = softmax_axis(scores, -1, true)?;
    let group = |range: &Range<usize>| -> Result<(Array, Array)> {
        let p = narrow(&probs, 3, range)?;
        let v = narrow(values, 2, range)?;
        Ok((p.sum_axis(-1, true)?, p.matmul(&v)?))
    };
    let mut scene = [&layout.front_keys, &layout.trailing_keys]
        .into_iter()
        .flatten();
    let (mut scene_mass, mut scene_value) = group(
        scene
            .next()
            .ok_or_else(|| Error::Msg("minimax-h3 protection: no scene keys".into()))?,
    )?;
    if let Some(range) = scene.next() {
        let (mass, value) = group(range)?;
        scene_mass = add(&scene_mass, &mass)?;
        scene_value = add(&scene_value, &value)?;
    }
    let (motion_mass, motion_value) = group(&layout.motion_keys)?;
    let weighted_scene = multiply(&scene_mass, Array::from_f32(layout.balance))?;
    let combined = add(&weighted_scene, &motion_mass)?;
    let floor = Array::from_f32(f32::MIN_POSITIVE);
    let safe_combined = maximum(&combined, &floor)?;
    let pool = add(&scene_mass, &motion_mass)?;
    let updated_scene = multiply(&pool, &divide(&weighted_scene, &safe_combined)?)?;
    let zero = Array::from_f32(0.0);
    let nonzero_groups = logical_and(
        &greater(&scene_mass, &zero)?,
        &greater(&motion_mass, &zero)?,
    )?;
    let delta = which(
        &nonzero_groups,
        &subtract(&updated_scene, &scene_mass)?,
        &zero,
    )?;
    let conditional_scene = divide(&scene_value, &maximum(&scene_mass, &floor)?)?;
    let conditional_motion = divide(&motion_value, &maximum(&motion_mass, &floor)?)?;
    let correction = multiply(&delta, &subtract(&conditional_scene, &conditional_motion)?)?;
    Ok(add(&probs.matmul(values)?, &correction)?)
}
