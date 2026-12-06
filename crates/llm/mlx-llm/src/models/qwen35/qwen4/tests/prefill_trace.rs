//! Physical Metal diagnostic for Qwen4 grouped versus one-row prefill with the real PEFT prompt.
//! Each layer starts from the same group-produced hidden input and identical prefix state. Only
//! signed extrema, the first differing element, and array shape are printed.

use super::*;
use crate::decode::{engine::seq_rows, step_profile::outputs};
use crate::primitives::nn::to_f32_host;

struct Difference {
    min: f32,
    max: f32,
    first: Option<usize>,
}

impl Difference {
    fn new() -> Self {
        Self {
            min: f32::INFINITY,
            max: f32::NEG_INFINITY,
            first: None,
        }
    }

    fn compare(&mut self, group: &[f32], other: &[f32], start: usize) {
        assert_eq!(group.len(), other.len());
        for (i, (&a, &b)) in group.iter().zip(other).enumerate() {
            let delta = a - b;
            if delta != 0.0 {
                self.first.get_or_insert(start + i);
            }
            self.min = self.min.min(delta);
            self.max = self.max.max(delta);
        }
    }

    fn print(&self, layer: usize, stage: &str, tensor: usize, shape: &[i32]) {
        if let Some(first) = self.first {
            println!("Q4 prefill layer={layer} stage={stage} tensor={tensor} shape={shape:?} first={first} min={} max={}", self.min, self.max);
        }
    }
}

/// Move only the new rows to the leading axis (cache K/V includes the old prefix).
fn time_first(name: &str, index: usize, a: &Array, count: i32) -> Result<Vec<f32>> {
    let axis = match name {
        "attention: projections and cache" if index < 3 => 2,
        "attention: index and selected tokens" | "attention: all tokens" => 2,
        "experts: routing" | "experts: the chosen ones" => 0,
        _ => 1,
    };
    let first = a.swap_axes(0, axis)?;
    let start = first.shape()[0] - count;
    assert!(
        start >= 0,
        "{name} output {index} has shape {:?}",
        a.shape()
    );
    to_f32_host(&first.try_index(start..)?)
}

pub(crate) fn trace(model: &Qwen35Model, prompt: &[i32], hit: usize, identity: &str) -> Result<()> {
    let mut whole = model.new_cache();
    whole.capture_boundary(hit as i32);
    let len = (prompt.len() - hit) as i32;
    let mut original = Vec::new();
    model.forward_hidden_with_block_hook(&input_ids(prompt), &mut whole, 0, &mut |_, x| {
        original.push(to_f32_host(&seq_rows(x, hit as i32, len)?)?);
        Ok(())
    })?;
    let mut group = whole.at_boundary(hit as i32)?;
    let mut single = group.clone();
    let suffix = &prompt[hit..];
    group.push_tokens(suffix)?;
    single.push_tokens(suffix)?;
    let mut x = model.embed_input_ids(&input_ids(suffix))?;
    let (cos, sin) = model.rope.cos_sin(len, hit as i32, model.compute_dtype())?;
    println!("Q4 prefill diagnostic identity={identity} prefix={hit} suffix={len}");
    for layer in 0..model.config().visit_count() {
        let (next, parts) = outputs::capture(|| model.visit(layer, &x, &cos, &sin, &mut group))?;
        let mut original_diff = Difference::new();
        original_diff.compare(&original[layer + 1], &to_f32_host(&next)?, 0);
        original_diff.print(layer, "whole vs split grouped output", 0, next.shape());

        let grouped = parts
            .iter()
            .map(|(name, arrays)| {
                arrays
                    .iter()
                    .enumerate()
                    .map(|(i, a)| time_first(name, i, a, len))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        let mut diffs: Vec<Vec<Difference>> = parts
            .iter()
            .map(|(_, arrays)| arrays.iter().map(|_| Difference::new()).collect())
            .collect();
        for token in 0..len {
            let row = |a: &Array| seq_rows(a, token, 1);
            let (_, observed) = outputs::capture(|| {
                model.visit(layer, &row(&x)?, &row(&cos)?, &row(&sin)?, &mut single)
            })?;
            assert_eq!(parts.len(), observed.len(), "layer {layer} phase count");
            for (phase, (name, arrays)) in observed.iter().enumerate() {
                assert_eq!(parts[phase].0, *name);
                for (i, a) in arrays.iter().enumerate() {
                    let got = time_first(name, i, a, 1)?;
                    let at = token as usize * got.len();
                    diffs[phase][i].compare(&grouped[phase][i][at..at + got.len()], &got, at);
                }
            }
        }
        for (phase, ((name, arrays), diffs)) in parts.iter().zip(diffs).enumerate() {
            for (i, (a, diff)) in arrays.iter().zip(diffs).enumerate() {
                diff.print(layer, &format!("{phase} {name}"), i, a.shape());
            }
        }
        x = next;
    }
    Ok(())
}
