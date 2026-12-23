//! Passive observation in the single-threaded CUDA proof. The independent
//! teacher runs only after this process has exited and released its lease.
use candle_core::{DType, Tensor};
use std::{
    cell::RefCell,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
};

struct Trace {
    root: PathBuf,
    heads: usize,
}
thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(super) fn capture(out: &Path, numerical: impl FnOnce()) {
    let root = out.join("boundaries");
    std::fs::create_dir(&root).unwrap();
    ACTIVE.set(Some(Trace { root, heads: 0 }));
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
    let mut bytes = Vec::with_capacity(values.len() * 2);
    for value in values {
        assert!(value.is_finite());
        bytes.extend_from_slice(&value.to_bits().to_le_bytes());
    }
    File::create_new(path).unwrap().write_all(&bytes).unwrap();
}

pub(super) fn boundary(index: usize, reference: bool, tokens: usize, x: &Tensor) {
    ACTIVE.with_borrow(|active| {
        if let Some(trace) = active {
            let case = match (tokens, reference) {
                (169, false) => "sft",
                (159, true) => "base",
                (159, false) => "grpo",
                _ => panic!("unexpected forward history"),
            };
            assert!(index <= 52);
            record(&trace.root.join(format!("{case}.{index}")), x, tokens, 6656);
        }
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
