//! Bounded, proof-only observation of the first two local decoder layers.
//! The stock block and isolated serial cache use the unchanged operators.
//! The additional B1 attention control sees only the actual block row's
//! legal K/V prefix, with the same stock folded GQA and BF16 output cast.
use std::{cell::RefCell, collections::BTreeMap};

use candle_core::{DType, Tensor};
use candle_layers::attention::{gqa_diagnostic, AttnMask, MASK_NEG};
use core_llm::glimmer::{HEAD_DIM, KV_HEADS, NUM_HEADS, SLIDING_WINDOW};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::error::Result;

const LAYERS: usize = 2;
const CAPTURE_CAP_BYTES: usize = 32 << 20;
const WORKING_SLACK_BYTES: usize = 1 << 20;
const PLANES: [&str; 29] = [
    "input",
    "norm",
    "q",
    "q_norm",
    "q_scaled",
    "q_rope",
    "k",
    "k_norm",
    "k_rope",
    "v",
    "cache_keys",
    "cache_values",
    "scores",
    "probabilities",
    "attention_f32",
    "attention",
    "gate",
    "gate_sigmoid",
    "o_in",
    "o",
    "post_attn",
    "residual",
    "pre_ff",
    "mlp_gate",
    "up",
    "down_in",
    "down",
    "post_ff",
    "tap",
];
const ATTENTION_PLANES: [&str; 4] = ["scores", "probabilities", "attention_f32", "attention"];

struct Plane {
    dtype: &'static str,
    shape: Vec<usize>,
    sha256: String,
    // Retained only inside the bounded child, so the component comparison
    // can compute exact differences. The report never contains these rows.
    values: Vec<f32>,
}

impl Plane {
    fn read(t: &Tensor, shape: Vec<usize>) -> Result<Self> {
        assert!(t.device().is_cuda());
        assert_eq!(shape.iter().product::<usize>(), t.elem_count());
        let flat = t.flatten_all()?;
        let mut hash = Sha256::new();
        let (dtype, values) = match t.dtype() {
            DType::BF16 => (
                "bf16",
                flat.to_vec1::<half::bf16>()?
                    .into_iter()
                    .map(|value| {
                        hash.update(value.to_bits().to_le_bytes());
                        value.to_f32()
                    })
                    .collect::<Vec<_>>(),
            ),
            DType::F32 => (
                "f32",
                flat.to_vec1::<f32>()?
                    .into_iter()
                    .inspect(|value| hash.update(value.to_bits().to_le_bytes()))
                    .collect::<Vec<_>>(),
            ),
            dtype => panic!("unexpected parity component dtype {dtype:?}"),
        };
        assert!(values.iter().all(|v| v.is_finite()));
        Ok(Self {
            dtype,
            shape,
            sha256: format!("{:x}", hash.finalize()),
            values,
        })
    }

    fn compare(&self, other: &Self, cache_only: bool) -> Value {
        assert_eq!(self.dtype, other.dtype);
        assert_eq!(self.shape, other.shape);
        assert_eq!(self.values.len(), other.values.len());
        let mut changed = 0usize;
        let mut first_changed = None;
        let mut peak = 0usize;
        let mut max_abs = 0f64;
        let mut sum_squared = 0f64;
        for (index, (&a, &b)) in self.values.iter().zip(&other.values).enumerate() {
            if a.to_bits() != b.to_bits() {
                changed += 1;
                first_changed.get_or_insert(index);
            }
            if !cache_only {
                let delta = (f64::from(a) - f64::from(b)).abs();
                sum_squared += delta * delta;
                if delta > max_abs {
                    max_abs = delta;
                    peak = index;
                }
            }
        }
        assert_eq!(changed == 0, self.sha256 == other.sha256);
        if cache_only {
            return json!({"dtype":self.dtype,"shape":self.shape,"block_sha256":self.sha256,
                "serial_sha256":other.sha256,"changed":changed});
        }
        json!({"dtype":self.dtype,"shape":self.shape,"block_sha256":self.sha256,
            "serial_sha256":other.sha256,"changed":changed,"first_changed":first_changed,
            "peak_index":peak,"max_abs":max_abs,"rmse":(sum_squared / self.values.len() as f64).sqrt(),
            "block_at_peak":self.values[peak],"serial_at_peak":other.values[peak]})
    }
}

type Row = BTreeMap<&'static str, Plane>;
type Layers = [Vec<Row>; LAYERS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Arm {
    Block,
    Serial(usize),
    Attention(usize),
}

struct Trace {
    base: usize,
    count: usize,
    arm: Arm,
    layer: Option<usize>,
    weighted: usize,
    unscaled: usize,
    block: Layers,
    serial: Layers,
    attention: Layers,
    future_nonzero: [Vec<Option<usize>>; LAYERS],
    capture_bytes: usize,
}

thread_local! {
    static ACTIVE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) struct Observation {
    pub components: Vec<Value>,
    pub same_input_attention: Vec<Value>,
    pub component_capture_bytes: usize,
}

pub(super) fn begin(base: usize, count: usize) {
    assert!((1..=super::DEPTH + 1).contains(&count));
    assert!(base + count < SLIDING_WINDOW);
    // The stock diagnostic inputs are the short frozen serving prompts.
    assert!(base + count <= 256);
    let layers = || std::array::from_fn(|_| (0..count).map(|_| Row::new()).collect());
    assert!(ACTIVE
        .replace(Some(Trace {
            base,
            count,
            arm: Arm::Block,
            layer: None,
            weighted: 0,
            unscaled: 0,
            block: layers(),
            serial: layers(),
            attention: layers(),
            future_nonzero: std::array::from_fn(|_| vec![None; count]),
            capture_bytes: 0,
        }))
        .is_none());
}

pub(super) fn abort() {
    ACTIVE.take();
}

pub(super) fn serial(row: usize) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            let prior = if row == 0 {
                Arm::Block
            } else {
                Arm::Serial(row - 1)
            };
            assert_eq!(trace.arm, prior);
            assert!(row < trace.count && trace.layer.is_none());
            trace.arm = Arm::Serial(row);
        }
    });
}

pub(crate) fn capturing() -> bool {
    ACTIVE.with_borrow(Option::is_some)
}

pub(crate) fn active() -> bool {
    ACTIVE.with_borrow(|slot| slot.as_ref().is_some_and(|trace| trace.layer.is_some()))
}

impl Trace {
    fn rows(&self, local_count: usize) -> Vec<(usize, usize)> {
        match self.arm {
            Arm::Block => {
                assert_eq!(local_count, self.count);
                (0..self.count).map(|row| (row, row)).collect()
            }
            Arm::Serial(row) | Arm::Attention(row) => {
                assert_eq!(local_count, 1);
                vec![(0, row)]
            }
        }
    }

    fn insert(&mut self, row: usize, name: &'static str, plane: Plane) {
        let layer = self.layer.expect("selected local layer");
        self.capture_bytes = self
            .capture_bytes
            .checked_add(plane.values.len() * 4)
            .unwrap();
        // Leave room for one bounded device->host staging read and the
        // summary. Cache operands remain inside this process.
        assert!(self.capture_bytes <= CAPTURE_CAP_BYTES - WORKING_SLACK_BYTES);
        let target = match self.arm {
            Arm::Block => &mut self.block,
            Arm::Serial(_) => &mut self.serial,
            Arm::Attention(_) => &mut self.attention,
        };
        assert!(
            target[layer][row].insert(name, plane).is_none(),
            "duplicate parity component {layer} row {row} {name}"
        );
    }

    fn record_rows(&mut self, name: &'static str, tensor: &Tensor) {
        assert_eq!(tensor.dim(0).unwrap(), 1);
        for (local, row) in self.rows(tensor.dim(1).unwrap()) {
            let plane = tensor.narrow(1, local, 1).unwrap();
            let shape = vec![plane.elem_count()];
            self.insert(row, name, Plane::read(&plane, shape).unwrap());
        }
    }
}

pub(crate) fn start_layer(layer: usize) {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            assert!(trace.layer.is_none());
            trace.layer = (layer < LAYERS).then_some(layer);
            trace.weighted = 0;
            trace.unscaled = 0;
        }
    });
}

pub(crate) fn end_layer() {
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot {
            if trace.layer.take().is_some() {
                assert_eq!((trace.weighted, trace.unscaled), (4, 2));
                assert!(!matches!(trace.arm, Arm::Attention(_)));
            }
        }
    });
}

pub(crate) fn observe(rows: &[(&'static str, &Tensor)]) {
    #[cfg(feature = "cuda")]
    crate::models::llama::glimmer_training::forward::observe(rows);
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|trace| trace.layer.is_some()) {
            assert!(!matches!(trace.arm, Arm::Attention(_)));
            for &(name, tensor) in rows {
                trace.record_rows(name, tensor);
            }
        }
    });
}

pub(crate) fn weighted(x: &Tensor, y: &Tensor) {
    let sites = [
        ("input", "norm"),
        ("o", "post_attn"),
        ("residual", "pre_ff"),
        ("down", "post_ff"),
    ];
    #[cfg(feature = "cuda")]
    crate::models::llama::glimmer_training::forward::norm(x, y, &sites, true);
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|trace| trace.layer.is_some()) {
            let (input, output) = sites[trace.weighted];
            trace.weighted += 1;
            trace.record_rows(input, x);
            trace.record_rows(output, y);
        }
    });
}

pub(crate) fn unscaled(x: &Tensor, y: &Tensor) {
    let sites = [("q", "q_norm"), ("k", "k_norm")];
    #[cfg(feature = "cuda")]
    crate::models::llama::glimmer_training::forward::norm(x, y, &sites, false);
    ACTIVE.with_borrow_mut(|slot| {
        if let Some(trace) = slot.as_mut().filter(|trace| trace.layer.is_some()) {
            let (input, output) = sites[trace.unscaled];
            trace.unscaled += 1;
            trace.record_rows(input, x);
            trace.record_rows(output, y);
        }
    });
}

// Observes the actual stock masked scores and probabilities supplied by the
// shared GQA kernel. The returned tensor is exactly the stock probability
// tensor; no diagnostic values can enter the model's actual value product.
fn probability_probe(scores: &Tensor, stock: &Tensor) -> Tensor {
    ACTIVE.with_borrow_mut(|slot| {
        let trace = slot.as_mut().unwrap();
        let layer = trace.layer.unwrap();
        assert_eq!(scores.dtype(), DType::F32);
        assert_eq!(stock.dtype(), DType::F32);
        assert_eq!(scores.dims(), stock.dims());
        let (b, kv_heads, grouped, keys) = scores.dims4().unwrap();
        let groups = NUM_HEADS / KV_HEADS;
        let local_count = grouped / groups;
        assert_eq!((b, kv_heads, grouped), (1, KV_HEADS, groups * local_count));
        let scores = scores
            .reshape((1, KV_HEADS, groups, local_count, keys))
            .unwrap();
        let probabilities = stock
            .reshape((1, KV_HEADS, groups, local_count, keys))
            .unwrap();
        for (local, row) in trace.rows(local_count) {
            let visible = trace.base + row + 1;
            let scores = scores
                .narrow(3, local, 1)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape((NUM_HEADS, keys))
                .unwrap();
            let probabilities = probabilities
                .narrow(3, local, 1)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape((NUM_HEADS, keys))
                .unwrap();
            assert!(visible <= keys);
            if trace.arm == Arm::Block {
                let future = keys - visible;
                let nonzero = if future == 0 {
                    0
                } else {
                    let masked = scores
                        .narrow(1, visible, future)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap();
                    assert!(masked.iter().all(|&v| v == MASK_NEG));
                    probabilities
                        .narrow(1, visible, future)
                        .unwrap()
                        .flatten_all()
                        .unwrap()
                        .to_vec1::<f32>()
                        .unwrap()
                        .into_iter()
                        .filter(|&v| v != 0.)
                        .count()
                };
                assert_eq!(nonzero, 0);
                assert!(trace.future_nonzero[layer][row].replace(nonzero).is_none());
            } else {
                assert_eq!(visible, keys);
            }
            for (name, tensor) in [("scores", scores), ("probabilities", probabilities)] {
                let tensor = tensor.narrow(1, 0, visible).unwrap();
                trace.insert(
                    row,
                    name,
                    Plane::read(&tensor, vec![NUM_HEADS, visible]).unwrap(),
                );
            }
        }
    });
    stock.clone()
}

fn observed_gqa(run: impl FnOnce() -> Result<Tensor>) -> Result<Tensor> {
    let mut result = None;
    gqa_diagnostic::run(probability_probe, || result = Some(run()));
    result.expect("stock GQA was called")
}

fn flat_plane(t: &Tensor) -> Result<Plane> {
    Plane::read(t, vec![t.elem_count()])
}

/// The `stock` closure is the original SDPA call, including its original
/// BF16-to-FP32 operands. The B1 control separately invokes the same shared
/// stock GQA on views of the block's actual BF16 cache and rotated query.
/// Only the stock attended FP32 tensor returns to the normal caller.
pub(crate) fn attend(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    mask: AttnMask<'_>,
    mode: core_llm::glimmer::source::Mode,
    stock: impl FnOnce() -> Result<Tensor>,
) -> Result<Tensor> {
    assert!(
        matches!(mask, AttnMask::SlidingCausal { window } if window as usize == SLIDING_WINDOW)
    );
    assert_eq!(
        (q.dtype(), k.dtype(), v.dtype()),
        (DType::BF16, DType::BF16, DType::BF16)
    );
    let (b, h, count, dim) = q.dims4()?;
    let (kb, kvh, keys, kd) = k.dims4()?;
    assert_eq!(
        (b, h, dim, kb, kvh, kd),
        (1, NUM_HEADS, HEAD_DIM, 1, KV_HEADS, HEAD_DIM)
    );
    assert_eq!(k.dims(), v.dims());
    let attended = observed_gqa(stock)?;
    assert_eq!(attended.dims(), q.dims());
    assert_eq!(attended.dtype(), DType::F32);
    let (arm, base, rows) = ACTIVE.with_borrow_mut(|slot| -> Result<_> {
        let trace = slot.as_mut().unwrap();
        let rows = trace.rows(count);
        let layer = trace.layer.unwrap();
        for &(local, row) in &rows {
            let visible = trace.base + row + 1;
            assert!(visible <= keys);
            let q_row = flat_plane(&q.narrow(2, local, 1)?)?;
            let plane = match trace.arm {
                Arm::Block => &trace.block[layer][row]["q_rope"],
                Arm::Serial(_) => &trace.serial[layer][row]["q_rope"],
                Arm::Attention(_) => unreachable!("control uses the shared GQA directly"),
            };
            assert_eq!(q_row.sha256, plane.sha256);
            trace.insert(row, "cache_keys", flat_plane(&k.narrow(2, 0, visible)?)?);
            trace.insert(row, "cache_values", flat_plane(&v.narrow(2, 0, visible)?)?);
            trace.insert(
                row,
                "attention_f32",
                flat_plane(&attended.narrow(2, local, 1)?)?,
            );
        }
        Ok((trace.arm, trace.base, rows))
    })?;
    if arm == Arm::Block {
        for (local, row) in rows {
            crate::decode::cancel::check_canceled()?;
            let visible = base + row + 1;
            let query = q.narrow(2, local, 1)?;
            let key = k.narrow(2, 0, visible)?;
            let value = v.narrow(2, 0, visible)?;
            ACTIVE.with_borrow_mut(|slot| slot.as_mut().unwrap().arm = Arm::Attention(row));
            let singleton = observed_gqa(|| {
                crate::primitives::attention::glimmer_gqa_f32_unrounded(
                    &query, &key, &value, scale, mask, mode,
                )
            })?;
            assert_eq!(singleton.dims(), query.dims());
            let rounded = singleton.to_dtype(DType::BF16)?;
            ACTIVE.with_borrow_mut(|slot| -> Result<()> {
                let trace = slot.as_mut().unwrap();
                trace.insert(row, "attention_f32", flat_plane(&singleton)?);
                trace.insert(row, "attention", flat_plane(&rounded)?);
                trace.arm = Arm::Block;
                Ok(())
            })?;
        }
    }
    Ok(attended)
}

pub(super) fn finish() -> Option<Observation> {
    let trace = ACTIVE.take()?;
    assert_eq!(trace.arm, Arm::Serial(trace.count - 1));
    assert!(trace.layer.is_none());
    let mut components = Vec::new();
    let mut same_input_attention = Vec::new();
    for layer in 0..LAYERS {
        for row in 0..trace.count {
            let block = &trace.block[layer][row];
            let serial = &trace.serial[layer][row];
            let attention = &trace.attention[layer][row];
            assert_eq!(block.len(), PLANES.len());
            assert_eq!(serial.len(), PLANES.len());
            assert_eq!(attention.len(), ATTENTION_PLANES.len());
            let planes = PLANES
                .into_iter()
                .map(|name| {
                    (
                        name.to_owned(),
                        block[name]
                            .compare(&serial[name], matches!(name, "cache_keys" | "cache_values")),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            components.push(json!({"layer":layer,"row":row,"planes":planes}));
            let planes = ATTENTION_PLANES
                .into_iter()
                .map(|name| {
                    (
                        name.to_owned(),
                        block[name].compare(&attention[name], false),
                    )
                })
                .collect::<serde_json::Map<_, _>>();
            same_input_attention.push(json!({"layer":layer,"row":row,
                "q_sha256":block["q_rope"].sha256,
                "visible_key_sha256":block["cache_keys"].sha256,"visible_value_sha256":block["cache_values"].sha256,
                "future_nonzero":trace.future_nonzero[layer][row].unwrap(),"planes":planes}));
        }
    }
    Some(Observation {
        components,
        same_input_attention,
        component_capture_bytes: trace.capture_bytes,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // Pure metadata math, including signed zero and cache-value redaction.
    // No tensors or native work are executed by the ordinary test runner.
    fn fixture(values: Vec<f32>) -> Plane {
        let mut hash = Sha256::new();
        for &v in &values {
            hash.update(half::bf16::from_f32(v).to_bits().to_le_bytes());
        }
        Plane {
            dtype: "bf16",
            shape: vec![values.len()],
            sha256: format!("{:x}", hash.finalize()),
            values,
        }
    }

    #[test]
    fn component_comparison_preserves_bits_and_redacts_cache_values() {
        let block = fixture(vec![0., 1., -2.]);
        let serial = fixture(vec![-0., 1.125, -2.25]);
        let observed = block.compare(&serial, false);
        assert_eq!(observed["changed"], 3);
        assert_eq!(observed["first_changed"], 0);
        assert_eq!(observed["peak_index"], 2);
        assert_eq!(observed["max_abs"], 0.25);
        assert_eq!(observed["block_at_peak"], -2.);
        assert_eq!(observed["serial_at_peak"], -2.25);
        assert_eq!(block.compare(&block, false)["first_changed"], Value::Null);
        let redacted = block.compare(&serial, true);
        assert_eq!(redacted.as_object().unwrap().len(), 5);
        assert_eq!(redacted["changed"], 3);
        assert!(redacted.get("block_at_peak").is_none());
        assert!(redacted.get("serial_at_peak").is_none());
    }
}
