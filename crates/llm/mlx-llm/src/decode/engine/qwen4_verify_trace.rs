//! Failure-only trace for the independent Qwen4 PEFT proof. Compare live target logits and a
//! one-token-at-a-time forward starting from the same speculative cache, before any rollback.

use super::{LogitsScope, Qwen35Cache, Qwen35Model, Result};
use mlx_rs::{Array, Dtype};
use std::cell::Cell;

thread_local!(static RECORD: Cell<bool> = const { Cell::new(false) });

pub(crate) fn record<T>(f: impl FnOnce() -> T) -> T {
    RECORD.set(true);
    let result = f();
    RECORD.set(false);
    result
}

pub(super) fn start(cache: &Qwen35Cache, scope: LogitsScope) -> Option<Qwen35Cache> {
    (RECORD.get() && scope == LogitsScope::All).then(|| cache.clone())
}

fn scores(row: &[f32]) -> Vec<(usize, f32)> {
    let mut ids = row.iter().copied().enumerate().collect::<Vec<_>>();
    ids.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ids.truncate(3);
    ids
}

pub(super) fn rows(
    model: &Qwen35Model,
    mut control: Option<Qwen35Cache>,
    input: &Array,
    offset: i32,
    scope: LogitsScope,
    logits: &Array,
) -> Result<()> {
    if !RECORD.get() {
        return Ok(());
    }
    let input = crate::primitives::nn::contiguous(&input.as_dtype(Dtype::Int32)?)?;
    let ids = input.as_slice::<i32>();
    let logits = logits.as_dtype(Dtype::Float32)?;
    let vocab = model.config().vocab_size as usize;
    for (index, row) in logits.as_slice::<f32>().chunks_exact(vocab).enumerate() {
        let index = if scope == LogitsScope::Last {
            ids.len() - 1
        } else {
            index
        };
        let id = ids[index];
        let at = offset + index as i32;
        let ranked = scores(row);
        if let Some(cache) = control.as_mut() {
            let single = model
                .decode_logits(&Array::from_slice(&[id], &[1, 1]), cache, at)?
                .as_dtype(Dtype::Float32)?;
            let single = single.as_slice::<f32>();
            let delta = row
                .iter()
                .zip(single)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0, f32::max);
            println!("target pos={at} offset={offset} inputs={ids:?} row={index} top={ranked:?} single_same_cache={:?} max_abs={delta}", scores(single));
        } else {
            println!("target pos={at} offset={offset} last_input={id} top={ranked:?}");
        }
    }
    Ok(())
}
