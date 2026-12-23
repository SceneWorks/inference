//! Manual Q8 projection control. Both arms use the same packed weights.
//! Keep the embedding, dense residual projections, head and cache unchanged.
use super::{Projection, QuantizedLinear, Result};
use crate::primitives::nn::to_f32_host;
use core_llm::glimmer::{
    HEAD_DIM, HIDDEN_SIZE, INTERMEDIATE_SIZE, KV_HEADS, NUM_HEADS, NUM_LAYERS,
};
use mlx_layers::{exec_policy::MlxExecPolicy, gen_core::exec_policy::ExecPolicy};
use mlx_rs::{
    ops::{dequantize, indexing::TryIndexOp, matmul},
    Array, Dtype,
};
use sha2::{Digest, Sha256};
use std::cell::RefCell;

const SLICE: i32 = 64;
const WIDTHS: [usize; 6] = [
    NUM_HEADS * HEAD_DIM,
    KV_HEADS * HEAD_DIM,
    KV_HEADS * HEAD_DIM,
    NUM_HEADS * HEAD_DIM,
    INTERMEDIATE_SIZE,
    INTERMEDIATE_SIZE,
];

struct Trace {
    chunks: &'static [usize],
    widened: bool,
    calls: usize,
    controls: Vec<u8>,
}

thread_local! { static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) }; }

pub(crate) fn run(chunks: &'static [usize], widened: bool, forward: impl FnOnce()) -> Vec<u8> {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            TRACE.with(|slot| slot.take());
        }
    }
    let _reset = Reset;
    TRACE.with(|slot| {
        assert!(slot
            .replace(Some(Trace {
                chunks,
                widened,
                calls: 0,
                controls: Vec::new(),
            }))
            .is_none())
    });
    forward();
    let trace = TRACE.with(|slot| slot.take().unwrap());
    assert_eq!(trace.calls, NUM_LAYERS * WIDTHS.len() * chunks.len());
    trace.controls
}

pub(super) fn active() -> bool {
    TRACE.with_borrow(Option::is_some)
}

fn widened(q: &QuantizedLinear, x: &Array) -> Result<Array> {
    // Cast only the live activation and affine metadata. The controller
    // disables MLX TF32 before launch. Materialize every BF16 result so
    // the graph cannot retain the transient FP32 operands of a layer.
    let wide = q.forward_upcast(&x.as_dtype(Dtype::Float32)?)?;
    assert_eq!(wide.dtype(), Dtype::Float32);
    let result = wide.as_dtype(Dtype::Bfloat16)?;
    MlxExecPolicy::new().materialize(&result)?;
    Ok(result)
}

/// Run the two packed kernels on exactly the same x and original full
/// dimensions. Independently decode 64 output channels for two FP32 dots
/// differing only by an intermediate BF16 rounding of the decoded weight.
/// Keep just the last query's BF16 values in private comparison scratch.
fn probe(bytes: &mut Vec<u8>, q: &QuantizedLinear, x: &Array, stock: &Array) -> Result<()> {
    let last = x.shape()[1] - 1;
    let input = x
        .try_index((0, last..last + 1, ..))?
        .as_dtype(Dtype::Float32)?;
    let mut hash = Sha256::new();
    for v in to_f32_host(&input)? {
        assert!(v.is_finite());
        hash.update(v.to_le_bytes());
    }
    bytes.extend_from_slice(&hash.finalize());
    let mut record = |a: &Array| -> Result<()> {
        assert_eq!(a.dtype(), Dtype::Bfloat16);
        let values = to_f32_host(a)?;
        assert_eq!(values.len(), SLICE as usize);
        for value in values {
            assert!(value.is_finite());
            bytes.extend_from_slice(&value.to_le_bytes());
        }
        Ok(())
    };
    record(&stock.try_index((0, last, ..SLICE))?)?;
    record(&widened(q, x)?.try_index((0, last, ..SLICE))?)?;
    let strip = |a: &Array| a.try_index((..SLICE, ..));
    let scales = strip(&q.scales)?.as_dtype(Dtype::Float32)?;
    let biases = strip(&q.biases)?.as_dtype(Dtype::Float32)?;
    let wide = dequantize(
        &strip(&q.weight)?,
        &scales,
        Some(&biases),
        q.group_size,
        q.bits,
    )?;
    assert_eq!(wide.dtype(), Dtype::Float32);
    let rounded = wide.as_dtype(Dtype::Bfloat16)?.as_dtype(Dtype::Float32)?;
    for weight in [&wide, &rounded] {
        let dot = matmul(&input, &weight.transpose_axes(&[1, 0])?)?;
        assert_eq!(dot.dtype(), Dtype::Float32);
        record(&dot.as_dtype(Dtype::Bfloat16)?)?;
    }
    Ok(())
}

pub(super) fn project(p: &Projection, x: &Array) -> Result<Option<Array>> {
    let Projection::Quantized(q) = p else {
        return Ok(None);
    };
    TRACE.with_borrow_mut(|slot| {
        let Some(trace) = slot else { return Ok(None) };
        let index = trace.calls / WIDTHS.len();
        let (chunk, layer) = (index / NUM_LAYERS, index % NUM_LAYERS);
        let n = WIDTHS[trace.calls % WIDTHS.len()] as i32;
        trace.calls += 1;
        let rows = trace.chunks[chunk] as i32;
        assert_eq!((q.bits, q.group_size, q.bias.is_none()), (8, 32, true));
        assert_eq!(q.weight.dtype(), Dtype::Uint32);
        assert_eq!(q.weight.shape(), [n, HIDDEN_SIZE as i32 / 4]);
        for a in [&q.scales, &q.biases] {
            assert_eq!(a.dtype(), Dtype::Bfloat16);
            assert_eq!(a.shape(), [n, HIDDEN_SIZE as i32 / 32]);
        }
        assert_eq!(x.shape(), [1, rows, HIDDEN_SIZE as i32]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        if trace.widened {
            if let Some(y) = super::glimmer_q8_equations::decoded(q, x)? {
                return Ok(Some(y));
            }
            return Ok(Some(widened(q, x)?));
        }
        let y = q.forward(x)?;
        assert_eq!(y.shape(), [1, rows, n]);
        assert_eq!(y.dtype(), Dtype::Bfloat16);
        if (rows > 1 || (chunk > 0 && trace.chunks[chunk - 1] > 1))
            && matches!(layer, 0 | 1 | 13 | 25 | 37 | 49)
        {
            probe(&mut trace.controls, q, x, &y)?;
        }
        Ok(Some(y))
    })
}
