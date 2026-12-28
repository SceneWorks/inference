//! Observe stock tensors and run detached controls on the single training thread. The independent
//! teacher runs only after this process has exited and released its lease.
use candle_core::{DType, Tensor};
use std::{
    cell::RefCell,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

mod controls;
pub(super) use controls::projections;
pub(crate) use controls::rms;

struct Trace {
    root: PathBuf,
    heads: usize,
    layer_zero: bool,
    weighted: usize,
    unscaled: usize,
}
thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn capturing() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

pub(super) fn capture(out: &Path, numerical: impl FnOnce()) {
    let root = out.join("boundaries");
    std::fs::create_dir(&root).unwrap();
    ACTIVE.set(Some(Trace {
        root,
        heads: 0,
        layer_zero: false,
        weighted: 0,
        unscaled: 0,
    }));
    numerical();
    assert_eq!(ACTIVE.take().unwrap().heads, 3);
}

fn record(path: &Path, x: &Tensor, rows: usize, width: usize) {
    assert!(x.device().is_cuda());
    assert_eq!(x.dtype(), DType::BF16);
    assert_eq!(x.dims().last(), Some(&width));
    assert_eq!(x.elem_count(), rows * width);
    let values = x
        .detach()
        .flatten_all()
        .unwrap()
        .to_vec1::<half::bf16>()
        .unwrap();
    write_bf16(path, &values);
}

fn write_bf16(path: &Path, values: &[half::bf16]) {
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        assert!(value.is_finite());
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    File::create_new(path).unwrap().write_all(&bytes).unwrap();
}

pub(super) fn boundary(index: usize, reference: bool, tokens: usize, x: &Tensor) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(trace) = active {
            let case = match (tokens, reference) {
                (169, false) => "sft",
                (159, true) => "base",
                (159, false) => "grpo",
                _ => panic!("unexpected forward history"),
            };
            assert!(index <= 52);
            trace.layer_zero = reference && index == 0;
            record(&trace.root.join(format!("{case}.{index}")), x, tokens, 6656);
        }
    });
}

// The stock unadapted pass has one 159-token block-zero history.
// Reuse the proof's actual weighted, unscaled and named tensor taps.
fn layer_zero(f: impl FnOnce(&Path)) {
    ACTIVE.with_borrow(|active| {
        if let Some(trace) = active.as_ref().filter(|t| t.layer_zero) {
            f(&trace.root);
        }
    });
}

pub(crate) fn norm(x: &Tensor, y: &Tensor, sites: &[(&str, &str)], weighted: bool) {
    let next = ACTIVE.with_borrow_mut(|slot| {
        let trace = slot.as_mut().filter(|t| t.layer_zero)?;
        let count = if weighted {
            &mut trace.weighted
        } else {
            &mut trace.unscaled
        };
        let site = sites[*count];
        *count += 1;
        Some(site)
    });
    if let Some((input, output)) = next {
        if input != "input" {
            // already saved in base.0
            observe(&[(input, x)]);
        }
        observe(&[(output, y)]);
    }
}

pub(crate) fn observe(rows: &[(&str, &Tensor)]) {
    layer_zero(|root| {
        for &(key, t) in rows {
            let width = match key {
                "norm" | "o" | "post_attn" | "residual" | "pre_ff" | "down" | "post_ff" => 6656,
                "q" | "q_norm" | "q_scaled" | "q_rope" | "attention" | "gate" | "gate_sigmoid"
                | "o_in" => 4096,
                "k" | "k_norm" | "k_rope" | "v" => 256,
                "mlp_gate" | "silu" | "up" | "down_in" => 19968,
                _ => panic!("unexpected block zero observation"),
            };
            assert_eq!(t.elem_count(), 159 * width);
            record(
                &root.join(format!("base.l0.{key}")),
                &t.detach()
                    .contiguous()
                    .unwrap()
                    .reshape((159, width))
                    .unwrap(),
                159,
                width,
            );
        }
    });
}

// Both actual score tiles include the absolute causal mask. Preserve
// negative infinity in the masked logits and reject other nonfinite data.
pub(super) fn tile(rows: usize, key: &str, t: &Tensor) {
    layer_zero(|root| {
        let (index, length) = match rows {
            128 => (0, 128),
            31 => (1, 159),
            _ => panic!("unexpected block zero attention tile"),
        };
        assert!(t.device().is_cuda());
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(
            t.dims(),
            &[2, rows * 16, if key == "pv" { 128 } else { length }]
        );
        let values = t.detach().flatten_all().unwrap().to_vec1::<f32>().unwrap();
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for value in values {
            assert!(value.is_finite() || (key == "scores" && value == f32::NEG_INFINITY));
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        File::create_new(root.join(format!("base.l0.{key}{index}")))
            .unwrap()
            .write_all(&bytes)
            .unwrap();
    });
}

// The existing numerical Audit verifies one SFT projection and then the
// base/adapted GRPO pair. Keep the unscaled BF16 operands of that same head.
pub(in super::super) fn head(normalized: &Tensor, logits: &Tensor) {
    ACTIVE.with_borrow_mut(|active| {
        if let Some(trace) = active {
            let (case, rows) = [("sft", 15), ("base", 1), ("grpo", 1)][trace.heads];
            record(
                &trace.root.join(format!("{case}.norm")),
                normalized,
                rows,
                6656,
            );
            record(
                &trace.root.join(format!("{case}.head")),
                logits,
                rows,
                202048,
            );
            trace.heads += 1;
        }
    });
}
