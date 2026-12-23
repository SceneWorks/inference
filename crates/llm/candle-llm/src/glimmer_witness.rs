//! Test-only taps at the ordinary Candle kernels and request boundaries.
//! Disabled until an ignored native proof explicitly starts a capture.
use candle_core::Tensor;
use std::{cell::RefCell, collections::BTreeMap};

#[derive(Default)]
pub(crate) struct Capture {
    pub rows: BTreeMap<String, Tensor>,
    pub tokens: Vec<i32>,
    pub restored: (i32, i32),
    pub last_draft: (i32, usize),
    pub rejected: Option<(i32, i32, usize)>,
    pub sampled: bool,
    pub decisions: Vec<f32>,
    layer: Option<(usize, bool)>,
    pub draft: bool,
    pub peft: bool,
}

thread_local! {
    static ACTIVE: RefCell<Option<Capture>> = const { RefCell::new(None) };
}

pub(crate) fn capture<T>(run: impl FnOnce() -> T) -> (T, Capture) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            ACTIVE.take();
        }
    }
    let _reset = Reset;
    assert!(ACTIVE.replace(Some(Capture::default())).is_none());
    (run(), ACTIVE.take().unwrap())
}

pub(crate) fn update(f: impl FnOnce(&mut Capture)) {
    ACTIVE.with_borrow_mut(|a| {
        if let Some(c) = a.as_mut() {
            f(c)
        }
    });
}

pub(crate) fn layer(i: usize, context: bool) {
    update(|c| c.layer = Some((i, context)));
}

pub(crate) fn record(key: &str, t: &Tensor) {
    update(|c| {
        if !c.draft {
            return;
        }
        let (name, context) = match c.layer {
            Some((i, true)) => (format!("layer{i}_context_{key}"), true),
            Some((i, false)) => (format!("layer{i}_{key}"), false),
            None => (key.to_owned(), key.starts_with("context_")),
        };
        if !context && key == "v" {
            return;
        }
        let n = t.dim(1).unwrap();
        let t = t.reshape((n, ())).unwrap();
        let sample = if context {
            let ids = Tensor::new(&[0u32, (n as u32 - 1) / 2, n as u32 - 1], t.device()).unwrap();
            t.index_select(&ids, 0).unwrap()
        } else {
            t
        };
        assert!(c.rows.insert(name, sample).is_none());
    });
}

pub(crate) fn adapter(
    (layer, target): (usize, core_llm::adapter::glimmer::Projection),
    x: &Tensor,
    base: &Tensor,
    residual: &Tensor,
    adapted: &Tensor,
) {
    update(|c| {
        if !c.peft {
            return;
        }
        for (name, t) in [
            ("input", x),
            ("base", base),
            ("residual", residual),
            ("adapted", adapted),
        ] {
            let key = format!(
                "witness.model.language_model.layers.{layer}.{}.{name}.f32le",
                target.peft_suffix()
            );
            c.rows.entry(key).or_insert_with(|| {
                let width = *t.dims().last().unwrap();
                t.reshape(((), width))
                    .unwrap()
                    .narrow(0, 0, 1)
                    .unwrap()
                    .force_contiguous()
                    .unwrap()
            });
        }
    });
}

/// Actual predictor rows, before the host policy draw, restricted to the
/// accepted candidates and the bonus/replacement token.
pub(crate) fn decisions(logits: &Tensor, committed: usize) {
    update(|c| {
        if c.sampled {
            let rows = logits
                .reshape(((), core_llm::glimmer::VOCAB_SIZE))
                .unwrap()
                .narrow(0, 0, committed)
                .unwrap();
            assert!(rows.device().is_cuda());
            c.decisions.extend(
                rows.flatten_all()
                    .unwrap()
                    .to_dtype(candle_core::DType::F32)
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap(),
            );
        }
    });
}
