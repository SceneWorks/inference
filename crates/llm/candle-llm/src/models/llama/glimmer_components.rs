//! Manual CUDA diagnostic only. Record both actual decoder layers over
//! the ordinary cache chunks, including the one-token forced steps.
//! Scratch rows stay inside the guarded job and cannot qualify a model.
use super::{DType, Result, Tensor};
use crate::primitives::nn;
use half::{bf16, f16};
use std::{cell::RefCell, fs::OpenOptions, io::Write, path::PathBuf};

struct Trace {
    root: PathBuf,
    candidate: bool,
    layer: Option<usize>,
    weighted: usize,
    unscaled: usize,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn run(name: &str, candidate: bool, forward: impl FnOnce()) {
    assert!(matches!(name, "short" | "tool" | "image"));
    let arm = if candidate { "rsqrt" } else { "current" };
    let root = PathBuf::from(std::env::var_os("GLIMMER_QUANT_NATIVE_OUTPUT").unwrap())
        .join(format!("{name}.{arm}"));
    std::fs::create_dir(&root).unwrap();
    TRACE.with(|slot| {
        assert!(slot
            .replace(Some(Trace {
                root,
                candidate,
                layer: None,
                weighted: 0,
                unscaled: 0
            }))
            .is_none());
        forward();
        assert!(slot.take().unwrap().layer.is_none());
    });
}

pub(crate) fn active() -> bool {
    TRACE.with(|slot| slot.borrow().is_some())
}

pub(super) fn start(index: usize) {
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            trace.layer = (index < 2).then_some(index);
            trace.weighted = 0;
            trace.unscaled = 0;
        }
    });
}

pub(super) fn end(output: &Tensor) {
    observe(&[("tap", output)]);
    TRACE.with(|slot| {
        if let Some(trace) = &mut *slot.borrow_mut() {
            if trace.layer.take().is_some() {
                assert_eq!((trace.weighted, trace.unscaled), (4, 2));
            }
        }
    });
}

fn save(trace: &Trace, key: &str, t: &Tensor) {
    let Some(layer) = trace.layer else { return };
    assert!(t.device().is_cuda());
    let path = trace.root.join(format!("{layer}.{key}"));
    let flat = t.flatten_all().unwrap();
    let bytes: Vec<u8> = match t.dtype() {
        DType::BF16 => flat
            .to_vec1::<bf16>()
            .unwrap()
            .into_iter()
            .flat_map(bf16::to_le_bytes)
            .collect(),
        DType::F16 => flat
            .to_vec1::<f16>()
            .unwrap()
            .into_iter()
            .flat_map(f16::to_le_bytes)
            .collect(),
        other => panic!("unexpected capture dtype {other:?}"),
    };
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .unwrap();
    assert!(file.metadata().unwrap().len() + bytes.len() as u64 <= 729 * 19968 * 2);
    file.write_all(&bytes).unwrap();
}

pub(super) fn observe(rows: &[(&str, &Tensor)]) {
    TRACE.with(|slot| {
        if let Some(trace) = &*slot.borrow() {
            for (key, t) in rows {
                save(trace, key, t);
            }
        }
    });
}

// The candidate uses the existing CUDA f32 rsqrtf reduction. Keep the
// complete FP32 offset weight until rounding the normalized result.
pub(super) fn rms_norm(x: &Tensor, weight: &Tensor, eps: f64) -> Result<Tensor> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(trace) = slot.as_mut().filter(|t| t.layer.is_some()) else {
            return nn::rms_norm(x, weight, eps);
        };
        let (input, output) = [
            ("input", "norm"),
            ("o", "post_attn"),
            ("residual", "pre_ff"),
            ("down", "post_ff"),
        ][trace.weighted];
        trace.weighted += 1;
        let y = if trace.candidate {
            candle_layers::norm::rms_norm_f32(x, weight, eps)?
        } else {
            nn::rms_norm(x, weight, eps)?
        };
        save(trace, input, x);
        save(trace, output, &y);
        if output == "norm" {
            let (codes, scale) = candle_layers::glimmer_int4::activation_witness(&y)?;
            save(trace, "codes", &codes.to_dtype(DType::BF16)?);
            save(trace, "scale", &scale);
        }
        Ok(y)
    })
}

pub(super) fn rms_norm_unscaled(x: &Tensor, eps: f64) -> Result<Tensor> {
    TRACE.with(|slot| {
        let mut slot = slot.borrow_mut();
        let Some(trace) = slot.as_mut() else {
            return nn::rms_norm_unscaled(x, eps);
        };
        let dim = x.dim(candle_core::D::Minus1)?;
        // Embedding normalization precedes the stack. Vision keeps the
        // existing implementation in both arms to isolate text changes.
        let y = if trace.candidate
            && (trace.layer.is_some() || dim == core_llm::glimmer::HIDDEN_SIZE)
        {
            let unit = Tensor::ones(dim, DType::F32, x.device())?;
            candle_layers::norm::rms_norm_f32(x, &unit, eps)?
        } else {
            nn::rms_norm_unscaled(x, eps)?
        };
        if trace.layer.is_some() {
            let (input, output) = [("q", "q_norm"), ("k", "k_norm")][trace.unscaled];
            trace.unscaled += 1;
            save(trace, input, x);
            save(trace, output, &y);
        }
        Ok(y)
    })
}
