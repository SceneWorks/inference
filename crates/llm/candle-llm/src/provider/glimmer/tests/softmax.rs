//! Nonqualifying softmax controls. Use a fresh ordinary cache per arm.
//! The W8A16 window also probes historical masked physical ring geometry.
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
    w8a16: bool,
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
    run_arms(root, case, false, forward);
}

pub(super) fn run_w8a16(root: &Path, case: &Case, forward: impl Fn()) {
    run_arms(root, case, true, forward);
}

fn run_arms(root: &Path, case: &Case, w8a16: bool, forward: impl Fn()) {
    let chunks = match case.name.as_str() {
        "window" if w8a16 => [vec![256; 9], vec![57], vec![1; 6]].concat(),
        "short" => vec![156, 1, 1, 1, 1, 1],
        "tool" => vec![256, 256, 212, 1, 1, 1, 1, 1],
        _ => panic!("unexpected diagnostic case"),
    };
    assert!(case.media.is_empty());
    let arms: &[&str] = if case.name == "window" {
        &["division", "stock", "physical-division", "physical-stock"]
    } else if w8a16 {
        &["division", "stock"]
    } else {
        &["stock", "division"]
    };
    assert_eq!(
        case.forced_ids.len(),
        if case.name == "window" { 6 } else { 5 }
    );
    assert_eq!(
        case.input_ids.len() + case.forced_ids.len(),
        chunks.iter().sum::<usize>()
    );
    for &arm in arms {
        TRACE.with_borrow_mut(|t| {
            assert!(t.is_none());
            *t = Some(Trace {
                root: root.into(),
                name: case.name.clone(),
                chunks: chunks.clone(),
                arm,
                calls: 0,
                recorded: false,
                w8a16,
            });
        });
        let run = || candle_layers::attention::gqa_diagnostic::run(probe, &forward);
        if arm.starts_with("physical-") {
            crate::models::llama::glimmer_components::with_physical_mask(run);
        } else {
            run();
        }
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
        let n = 1 + case.forced_ids.len();
        assert_eq!(logits.len(), n * 202048);
        t.write(&format!("logits.{}", t.arm), logits);
        for (tap, values) in taps.into_iter().zip(rows) {
            assert_eq!(values.len(), n * 6656);
            t.write(&format!("tap{tap}.{}", t.arm), values);
        }
        t.recorded = true;
        true
    })
}

fn probe(scores: &Tensor, ordinary: &Tensor) -> Tensor {
    TRACE.with_borrow_mut(|trace| {
        let t = trace.as_mut().unwrap();
        let (chunk, layer) = (t.calls / 52, t.calls % 52);
        t.calls += 1;
        let q = t.chunks[chunk];
        let end = t.chunks[..=chunk].iter().sum::<usize>();
        let physical = t.arm.starts_with("physical-");
        let k = if layer % 4 == 3 {
            end
        } else if q == 1 && !physical {
            end.min(2048)
        } else {
            end.min(2047 + 256)
        };
        assert_eq!(scores.dims(), [1, 2, 16 * q, k]);
        assert_eq!(ordinary.dims(), scores.dims());
        assert_eq!(scores.dtype(), DType::F32);
        assert_eq!(ordinary.dtype(), DType::F32);
        assert!(scores.is_contiguous() && scores.device().is_cuda());
        // W8A16 now supplies the stock reciprocal result. Replay the
        // historical division arm explicitly on these same masked scores.
        // The BF16 adapter diagnostic still receives division by default.
        if t.arm.ends_with("stock") {
            return if t.w8a16 {
                ordinary.clone()
            } else {
                candle_nn::ops::softmax_last_dim(scores).unwrap()
            };
        }
        let division = if t.w8a16 {
            candle_layers::attention::AttentionOp::glimmer_softmax(scores).unwrap()
        } else {
            ordinary.clone()
        };
        // W8A16 samples the last query of head zero in a local and a
        // global layer. Also observe the physical local mask after wrap.
        let sample = if !t.w8a16 {
            (layer == 0).then(|| (chunk.to_string(), 0, q))
        } else if physical {
            (layer == 0 && q == 1).then(|| (format!("{chunk}.physical"), q - 1, 1))
        } else {
            matches!(layer, 0 | 3).then(|| (format!("{chunk}.{layer}"), q - 1, 1))
        };
        if let Some((stem, start, count)) = sample {
            let rows = |x: &Tensor| {
                x.reshape((32 * q, k))
                    .unwrap()
                    .narrow(0, start, count)
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let head = rows(scores);
            let stock = if t.w8a16 {
                rows(ordinary)
            } else {
                candle_nn::ops::softmax_last_dim(&head).unwrap()
            };
            let operands =
                candle_quant_kernels::glimmer_softmax::diagnostic_operands(&head).unwrap();
            let direct = rows(&division);
            for (key, matrix) in [
                ("scores", &head),
                ("stock", &stock),
                ("division", &direct),
                ("operands", &operands),
            ] {
                t.write(
                    &format!("{stem}.{key}"),
                    &matrix.flatten_all().unwrap().to_vec1::<f32>().unwrap(),
                );
            }
        }
        division
    })
}
