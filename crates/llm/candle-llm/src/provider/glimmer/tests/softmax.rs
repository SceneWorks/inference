//! Manual nonqualifying diagnostic. Both arms traverse the ordinary target
//! with fresh caches. Only the normalization of the masked FP32 scores varies.
use super::Case;
use candle_core::{DType, Tensor};
use std::cell::RefCell;
use std::io::Write;
use std::path::{Path, PathBuf};

struct Trace {
    root: PathBuf,
    name: String,
    chunks: Vec<usize>,
    arm: &'static str,
    calls: usize,
    recorded: bool,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

impl Trace {
    fn write(&self, key: &str, values: &[f32]) {
        assert!(values.iter().all(|x| x.is_finite()));
        let bytes: Vec<_> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        let path = self.root.join(format!("{}.{key}.f32le", self.name));
        std::fs::File::create_new(path)
            .unwrap()
            .write_all(&bytes)
            .unwrap();
    }
}

pub(super) fn run(root: &Path, case: &Case, forward: impl Fn()) {
    let chunks = match case.name.as_str() {
        "short" => vec![156, 1, 1, 1, 1, 1],
        "tool" => vec![256, 256, 212, 1, 1, 1, 1, 1],
        _ => panic!("unexpected diagnostic case"),
    };
    assert!(case.media.is_empty());
    assert_eq!(case.forced_ids.len(), 5);
    assert_eq!(case.input_ids.len() + 5, chunks.iter().sum::<usize>());
    for arm in ["stock", "division"] {
        TRACE.with_borrow_mut(|t| {
            assert!(t.is_none());
            *t = Some(Trace {
                root: root.into(),
                name: case.name.clone(),
                chunks: chunks.clone(),
                arm,
                calls: 0,
                recorded: false,
            });
        });
        candle_layers::attention::gqa_diagnostic::run(probe, &forward);
        let t = TRACE.take().unwrap();
        assert!(t.recorded);
        assert_eq!(t.calls, 52 * chunks.len());
    }
}

pub(super) fn record(case: &Case, logits: &[f32], taps: [usize; 5], rows: &[Vec<f32>; 5]) -> bool {
    TRACE.with_borrow_mut(|trace| {
        let Some(t) = trace else { return false };
        assert_eq!(case.name, t.name);
        assert!(!t.recorded);
        assert_eq!(logits.len(), 6 * 202048);
        t.write(&format!("logits.{}", t.arm), logits);
        for (tap, values) in taps.into_iter().zip(rows) {
            assert_eq!(values.len(), 6 * 6656);
            t.write(&format!("tap{tap}.{}", t.arm), values);
        }
        t.recorded = true;
        true
    })
}

fn probe(scores: &Tensor, division: &Tensor) -> Tensor {
    TRACE.with_borrow_mut(|trace| {
        let t = trace.as_mut().unwrap();
        let (chunk, layer) = (t.calls / 52, t.calls % 52);
        t.calls += 1;
        let q = t.chunks[chunk];
        let k = t.chunks[..=chunk].iter().sum::<usize>();
        assert!((32..=2048).contains(&k));
        assert_eq!(scores.dims(), [1, 2, 16 * q, k]);
        assert_eq!(division.dims(), scores.dims());
        assert_eq!(scores.dtype(), DType::F32);
        assert_eq!(division.dtype(), DType::F32);
        assert!(scores.is_contiguous() && scores.device().is_cuda());
        if t.arm == "stock" {
            return candle_nn::ops::softmax_last_dim(scores).unwrap();
        }
        if layer == 0 {
            // First query head of every prefill and forced-token block.
            // Replay stock independently on the same current scores.
            let head = scores
                .reshape((32 * q, k))
                .unwrap()
                .narrow(0, 0, q)
                .unwrap();
            let stock = candle_nn::ops::softmax_last_dim(&head).unwrap();
            let operands =
                candle_quant_kernels::glimmer_softmax::diagnostic_operands(&head).unwrap();
            for (key, matrix) in [("scores", &head), ("stock", &stock), ("division", division)] {
                let sample = matrix.flatten_all().unwrap().narrow(0, 0, q * k).unwrap();
                t.write(&format!("{chunk}.{key}"), &sample.to_vec1::<f32>().unwrap());
            }
            t.write(
                &format!("{chunk}.operands"),
                &operands.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
            );
        }
        division.clone()
    })
}
