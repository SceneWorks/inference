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

fn probe(scores: &Tensor, stock: &Tensor) -> Tensor {
    TRACE.with_borrow_mut(|trace| {
        let t = trace.as_mut().unwrap();
        let (chunk, layer) = (t.calls / 52, t.calls % 52);
        t.calls += 1;
        let q = t.chunks[chunk];
        let k = t.chunks[..=chunk].iter().sum::<usize>();
        assert!((32..=2048).contains(&k));
        assert_eq!(scores.dims(), [1, 2, 16 * q, k]);
        assert_eq!(stock.dims(), scores.dims());
        assert_eq!(scores.dtype(), DType::F32);
        assert_eq!(stock.dtype(), DType::F32);
        assert!(scores.is_contiguous() && scores.device().is_cuda());
        if t.arm == "stock" {
            return stock.clone();
        }
        let (division, operands) = divide(scores, q, k);
        if layer == 0 {
            // First query head of every prefill and forced-token block.
            for (key, matrix) in [
                ("scores", scores),
                ("stock", stock),
                ("division", &division),
            ] {
                let sample = matrix.flatten_all().unwrap().narrow(0, 0, q * k).unwrap();
                t.write(&format!("{chunk}.{key}"), &sample.to_vec1::<f32>().unwrap());
            }
            t.write(
                &format!("{chunk}.operands"),
                &operands.to_vec1::<f32>().unwrap(),
            );
        }
        division
    })
}

#[cfg(not(feature = "cuda"))]
fn divide(_: &Tensor, _: usize, _: usize) -> (Tensor, Tensor) {
    panic!("CUDA required")
}

#[cfg(feature = "cuda")]
fn divide(scores: &Tensor, q: usize, k: usize) -> (Tensor, Tensor) {
    use candle_core::cuda_backend::cudarc::driver::{LaunchConfig, PushKernelArg};
    use candle_core::{op::BackpropOp, CudaStorage, Device, Storage};
    let Device::Cuda(dev) = scores.device() else {
        panic!("CUDA required")
    };
    let function = crate::primitives::GLIMMER_SOFTMAX_DIAGNOSTIC
        .compiled(dev)
        .unwrap()
        .function("glimmer_divide")
        .unwrap();
    let (xs, layout) = scores.storage_and_layout();
    let Storage::Cuda(xs) = &*xs else {
        panic!("CUDA required")
    };
    let values = xs
        .as_cuda_slice::<f32>()
        .unwrap()
        .slice(layout.start_offset()..);
    let rows = u32::try_from(32 * q).unwrap();
    let columns = u32::try_from(k).unwrap();
    let capture = u32::try_from(q).unwrap();
    let size = q * (k + 1);
    // The score layout and dimensions were checked above. Each live warp
    // initializes a full row, and the first head also writes K+1 operands.
    unsafe {
        let mut out = dev.alloc::<f32>(scores.elem_count()).unwrap();
        let mut sample = dev.alloc::<f32>(size).unwrap();
        dev.cuda_stream()
            .launch_builder(&function)
            .arg(&values)
            .arg(&mut out)
            .arg(&mut sample)
            .arg(&rows)
            .arg(&columns)
            .arg(&capture)
            .launch(LaunchConfig {
                grid_dim: (rows.div_ceil(4), 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            })
            .unwrap();
        let wrap = |v, shape| {
            Tensor::from_storage(
                Storage::Cuda(CudaStorage::wrap_cuda_slice(v, dev.clone())),
                shape,
                BackpropOp::none(),
                false,
            )
        };
        (
            wrap(out, scores.shape().clone()),
            wrap(sample, candle_core::Shape::from_dims(&[size])),
        )
    }
}
