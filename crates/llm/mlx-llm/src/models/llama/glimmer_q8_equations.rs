//! Bounded Q8 arithmetic comparisons for the ignored native proof only.
//! Rows and packed planes never leave the guarded private scratch directory.
use super::{
    glimmer_q8_diagnostic, glimmer_training_attention, AttnMask, QuantizedLinear, RmsSite,
    TokenEmbedding,
};
use crate::{
    primitives::nn::{to_f32_host, vector_rms_ops},
    Result,
};
use core_llm::glimmer as g;
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy};
use mlx_rs::{
    ops::{concatenate_axis, dequantize, indexing::TryIndexOp, matmul},
    Array, Dtype,
};
use sha2::{Digest, Sha256};
use std::cell::RefCell;

const ROWS: i32 = 512;
const H: i32 = g::HIDDEN_SIZE as i32;
pub(crate) const ARMS: &[&str] = &["wide", "decoded", "attention", "both"];

#[derive(Default)]
struct Measure {
    calls: u64,
    elements: u64,
    changed: u64,
    maximum: f64,
    squared: f64,
    hash: Sha256,
}

impl Measure {
    fn compare(&mut self, actual: &Array, control: &Array) -> Result<()> {
        assert_eq!(actual.dtype(), Dtype::Bfloat16);
        assert_eq!(control.dtype(), Dtype::Bfloat16);
        assert_eq!(actual.shape(), control.shape());
        self.calls += 1;
        self.elements += actual.size() as u64;
        let a = to_f32_host(actual)?;
        let b = to_f32_host(control)?;
        for (&x, &y) in a.iter().zip(&b) {
            let d = (f64::from(x) - f64::from(y)).abs();
            assert!(d.is_finite());
            self.changed += u64::from(d != 0.);
            self.maximum = self.maximum.max(d);
            self.squared += d * d;
            self.hash.update(x.to_le_bytes());
            self.hash.update(y.to_le_bytes());
        }
        Ok(())
    }

    fn append(self, bytes: &mut Vec<u8>) {
        for x in [self.calls, self.elements, self.changed] {
            bytes.extend(x.to_le_bytes());
        }
        bytes.extend(self.maximum.to_le_bytes());
        bytes.extend((self.squared / self.elements as f64).sqrt().to_le_bytes());
        bytes.extend(self.hash.finalize());
    }
}

struct State {
    chunks: &'static [usize],
    chunk: usize,
    decoded: bool,
    grouped: bool,
    layers: usize,
    rows: usize,
    controls: [Measure; 5],
    output: Vec<u8>,
}
thread_local! { static TRACE:RefCell<Option<State>>=const{RefCell::new(None)}; }

pub(crate) fn run(chunks: &'static [usize], arm: &str, forward: impl FnOnce()) -> Vec<u8> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.take();
        }
    }
    let _reset = Reset;
    assert!(ARMS.contains(&arm));
    let state = State {
        chunks,
        chunk: 0,
        decoded: matches!(arm, "decoded" | "both"),
        grouped: matches!(arm, "attention" | "both"),
        layers: 0,
        rows: 0,
        controls: Default::default(),
        output: Vec::new(),
    };
    assert!(TRACE.replace(Some(state)).is_none());
    // The existing control verifies every packed shape, order and call count.
    assert!(glimmer_q8_diagnostic::run(chunks, true, forward).is_empty());
    let mut state = TRACE.take().unwrap();
    assert_eq!(state.chunk, chunks.len());
    assert_eq!(state.layers, g::NUM_LAYERS * chunks.len());
    assert_eq!(state.rows, 2 * state.layers);
    for m in state.controls {
        m.append(&mut state.output);
    }
    state.output
}

fn materialize(x: &Array) -> Result<()> {
    MlxExecPolicy::new().materialize(x)?;
    Ok(())
}

// Only gather the requested tokens. Compare the ordinary gather with
// explicit FP32 affine decode and one BF16 rounding. Never substitute it.
pub(super) fn embedding(table: &TokenEmbedding, ids: &Array, actual: &Array) -> Result<()> {
    TRACE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return Ok(()) };
        let n = t.chunks[t.chunk] as i32;
        assert_eq!(t.layers, t.chunk * g::NUM_LAYERS);
        t.chunk += 1;
        assert_eq!(ids.shape(), [1, n]);
        let TokenEmbedding::Quantized {
            inner: q,
            cpu_pinned: false,
        } = table
        else {
            panic!("wrong Q8 embedding")
        };
        assert_eq!((q.group_size, q.bits), (32, 8));
        let indices = ids.reshape(&[-1])?;
        let gather = |a: &Array| -> Result<Array> {
            Ok(a.take_axis(&indices, 0)?.as_dtype(Dtype::Float32)?)
        };
        let rows = dequantize(
            &q.weight.take_axis(&indices, 0)?,
            &gather(&q.scales)?,
            Some(&gather(&q.biases)?),
            32,
            8,
        )?;
        assert_eq!(rows.dtype(), Dtype::Float32);
        t.controls[0].compare(
            actual,
            &rows.as_dtype(Dtype::Bfloat16)?.reshape(&[1, n, H])?,
        )
    })
}

/// The final query of every prefill chunk, all four sandwich norms, Q/K
/// and embedding. Replay the full reduction order on the same input row.
pub(super) fn rms(
    site: RmsSite,
    x: &Array,
    w: Option<&Array>,
    eps: f32,
    actual: &Array,
) -> Result<()> {
    TRACE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return Ok(()) };
        let rows = t.chunks[t.chunk - 1];
        if rows == 1 {
            return Ok(());
        }
        let (index, width, heads) = match site {
            RmsSite::Embed => (1, g::HIDDEN_SIZE, 1),
            RmsSite::Block => (2, g::HIDDEN_SIZE, 1),
            RmsSite::Query => (3, g::HEAD_DIM, g::NUM_HEADS),
            RmsSite::Key => (4, g::HEAD_DIM, g::KV_HEADS),
        };
        assert_eq!(x.size(), rows * heads * width);
        let last = |a: &Array| -> Result<Array> {
            Ok(a.reshape(&[-1, width as i32])?
                .try_index((rows * heads - 1) as i32)?)
        };
        let (replay, _) = vector_rms_ops(&last(x)?, w, eps, width as i32)?;
        t.controls[index].compare(&last(actual)?, &replay)
    })
}

/// Keep a single query per prefill piece. Post-MLP rows at the five taps
/// are also checked against the complete native predictor files.
pub(super) fn residual(x: &Array, mlp: bool) -> Result<()> {
    TRACE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return Ok(()) };
        let rows = t.chunks[t.chunk - 1] as i32;
        assert_eq!(x.shape(), [1, rows, H]);
        assert_eq!(t.rows % 2, usize::from(mlp));
        assert_eq!(t.rows / 2 + 1, t.layers);
        t.rows += 1;
        if rows > 1 {
            for v in to_f32_host(&x.try_index((0, rows - 1, ..))?)? {
                assert!(v.is_finite());
                t.output.extend(v.to_le_bytes());
            }
        }
        Ok(())
    })
}

/// Decode at most 512 outputs per tile. Never split a dot over the K axis.
/// Materialize before retaining a tile so it cannot keep a decoded matrix.
pub(super) fn decoded(q: &QuantizedLinear, x: &Array) -> Result<Option<Array>> {
    if !TRACE.with_borrow(|s| s.as_ref().is_some_and(|t| t.decoded)) {
        return Ok(None);
    }
    let n = q.weight.shape()[0];
    let tokens = x.shape()[1];
    let input = x.as_dtype(Dtype::Float32)?.reshape(&[tokens, H])?;
    let mut out = Vec::new();
    for start in (0..n).step_by(ROWS as usize) {
        crate::decode::cancel::check_prefill()?;
        let end = (start + ROWS).min(n);
        let tile = |a: &Array| a.try_index((start..end, ..));
        let scales = tile(&q.scales)?.as_dtype(Dtype::Float32)?;
        let biases = tile(&q.biases)?.as_dtype(Dtype::Float32)?;
        let w = dequantize(&tile(&q.weight)?, &scales, Some(&biases), 32, 8)?;
        assert_eq!(w.shape(), [end - start, H]);
        assert_eq!(w.dtype(), Dtype::Float32);
        let wide = matmul(&input, &w.swap_axes(-1, -2)?)?;
        assert_eq!(wide.dtype(), Dtype::Float32);
        let fragment = wide.as_dtype(Dtype::Bfloat16)?;
        materialize(&fragment)?;
        out.push(fragment);
    }
    let refs: Vec<_> = out.iter().collect();
    let result = concatenate_axis(&refs, 1)?.reshape(&[1, tokens, n])?;
    materialize(&result)?;
    Ok(Some(result))
}

/// Absolute query start is fixed by the actual chunk schedule. A retained
/// local prefix starts later than the full prefix. Subtract its start from
/// both axes, preserving every absolute q-k distance in the causal mask.
pub(super) fn attention(
    q: &Array,
    k: &Array,
    v: &Array,
    mask: AttnMask<'_>,
    layer: usize,
) -> Result<Option<Array>> {
    TRACE.with_borrow_mut(|slot| {
        let Some(t) = slot else { return Ok(None) };
        assert_eq!(t.layers % g::NUM_LAYERS, layer);
        t.layers += 1;
        let start = t.chunks[..t.chunk - 1].iter().sum::<usize>();
        let n = t.chunks[t.chunk - 1];
        let window = match mask {
            AttnMask::SlidingCausal { window }
                if layer % 4 != 3 && window == g::SLIDING_WINDOW as i32 =>
            {
                Some(window)
            }
            AttnMask::Causal if layer % 4 == 3 => None,
            _ => panic!("wrong frozen Q8 attention mask"),
        };
        let retained = window.map_or(start, |w| start.min(w as usize - 1));
        assert_eq!(
            q.shape(),
            [1, g::NUM_HEADS as i32, n as i32, g::HEAD_DIM as i32]
        );
        assert_eq!(
            k.shape(),
            [
                1,
                g::KV_HEADS as i32,
                (retained + n) as i32,
                g::HEAD_DIM as i32
            ]
        );
        assert_eq!(k.shape(), v.shape());
        if !t.grouped {
            return Ok(None);
        }
        glimmer_training_attention::grouped(
            q,
            k,
            v,
            window,
            retained as i32,
            |a, b| Ok(matmul(a, b)?),
            materialize,
        )
        .map(Some)
    })
}
