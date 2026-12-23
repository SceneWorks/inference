//! Manual INT4 diagnostic only. Replay the contiguous FP32 reduction geometry
//! of the *full* independent teacher rows, including on a forced-token step.
//! Neither the six-row output norm nor the vision tower uses this substitution.
use crate::primitives::nn::to_f32_host;
use crate::Result;
use core_llm::glimmer as g;
use mlx_rs::{ops::indexing::TryIndexOp, Array, Dtype};
use std::{cell::RefCell, collections::BTreeMap, io::Write};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub(super) enum Site {
    Embed,
    Block,
    Query,
    Key,
}

struct Trace {
    prompt: usize,
    vector: bool,
    counts: [usize; 4],
    // Private controls sorted by predictor, site, and call within the predictor.
    controls: BTreeMap<(usize, Site, usize), Vec<f32>>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn run(prompt: usize, controls: Option<std::fs::File>, run_case: impl FnOnce()) {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.with(|t| t.take());
        }
    }
    assert!(matches!(prompt, 156 | 159 | 724));
    let trace = Trace {
        prompt,
        vector: controls.is_none(),
        counts: [0; 4],
        controls: BTreeMap::new(),
    };
    assert!(TRACE.with(|t| t.replace(Some(trace))).is_none());
    let _reset = Reset;
    run_case();
    let trace = TRACE.with(|t| t.take().unwrap());
    let blocks = 6 * g::NUM_LAYERS;
    assert_eq!(trace.counts, [6, 4 * blocks, blocks, blocks]);
    if let Some(file) = controls {
        // First two predictors: embedding, four block norms and the last Q/K
        // head on the final token of each of three layers.
        assert_eq!(trace.controls.len(), 2 * (1 + 3 * 6));
        let mut writer = std::io::BufWriter::new(file);
        for value in trace.controls.into_values().flatten() {
            assert!(value.is_finite());
            writer.write_all(&value.to_le_bytes()).unwrap();
        }
        writer.flush().unwrap();
    }
}

pub(super) fn observe(
    site: Site,
    x: &Array,
    weight: Option<&Array>,
    eps: f32,
    native: Array,
) -> Result<Array> {
    super::glimmer_q8_equations::rms(site, x, weight, eps, &native)?;
    TRACE.with(|t| {
        let mut trace = t.borrow_mut();
        let Some(trace) = trace.as_mut() else {
            return Ok(native);
        };
        let (per_token_step, heads, width) = match site {
            Site::Embed => (1, 1, g::HIDDEN_SIZE),
            Site::Block => (4 * g::NUM_LAYERS, 1, g::HIDDEN_SIZE),
            Site::Query => (g::NUM_LAYERS, g::NUM_HEADS, g::HEAD_DIM),
            Site::Key => (g::NUM_LAYERS, g::KV_HEADS, g::HEAD_DIM),
        };
        let count = &mut trace.counts[site as usize];
        let (step, index) = (*count / per_token_step, *count % per_token_step);
        *count += 1;
        let tokens = if step == 0 { trace.prompt } else { 1 };
        assert_eq!(x.size(), tokens * heads * width);
        assert_eq!(x.shape().last().copied(), Some(width as i32));
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        assert_eq!(native.dtype(), Dtype::Bfloat16);
        assert_eq!(weight.is_some(), site == Site::Block);
        if let Some(w) = weight {
            assert_eq!(w.dtype(), Dtype::Float32);
            assert_eq!(w.size(), width);
        }
        let layer = if site == Site::Block {
            index / 4
        } else {
            index
        };
        if trace.vector {
            return Ok(native);
        }
        // Freeze the historical control even after the native kernel ships.
        let stock = match weight {
            Some(w) => mlx_layers::norm::rms_norm_f32(x, w, eps)?,
            None => crate::primitives::nn::rms_norm_unscaled(x, eps)?,
        };
        if step < 2 && matches!(layer, 0 | 25 | 37) {
            let row = |values: &Array| -> Result<Array> {
                Ok(values
                    .reshape(&[-1, width as i32])?
                    .try_index((tokens * heads - 1) as i32)?)
            };
            let input = row(x)?;
            let (candidate, mean) =
                crate::primitives::nn::vector_rms_ops(&input, weight, eps, width as i32)?;
            let actual = to_f32_host(&row(&native)?)?;
            assert_eq!(
                actual,
                to_f32_host(&candidate)?,
                "native RMS vs composable order"
            );
            let mut data = vec![eps];
            data.extend(to_f32_host(&mean)?);
            data.extend(to_f32_host(&input)?);
            if let Some(w) = weight {
                data.extend(to_f32_host(w)?);
            }
            data.extend(to_f32_host(&row(&stock)?)?);
            data.extend(actual);
            assert!(trace.controls.insert((step, site, index), data).is_none());
        }
        Ok(stock)
    })
}
