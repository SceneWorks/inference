//! INT4 decoder operands for the MLX own-input step diagnostic (SW-7687). It copies
//! selected rows of one frozen case, in the files that the Candle capture writes, and
//! changes no operand. See `quant_native.md`. With a LoRA adapter it also saves the planes of each
//! adapted projection, for INT4 and dense BF16. See `lora_layers_v1.md`.
use super::KV;
use crate::primitives::nn::contiguous;
use core_llm::glimmer::NUM_LAYERS;
use half::{bf16, f16};
use mlx_layers::glimmer_int4::{observe_projections, Packed};
use mlx_rs::{ops::indexing::TryIndexOp, Array, Dtype};
use std::{
    cell::RefCell,
    collections::BTreeMap,
    io::Write,
    path::{Path, PathBuf},
};

/// Local 0, 37 and 49, global 3 and 51. Layers 37 and 49 are also whole-model taps.
const LAYERS: [usize; 5] = [0, 3, 37, 49, 51];
/// Rows of the first case that are saved for every layer.
const EVERY_LAYER: &[(usize, usize)] = &[(153, 161)];
/// Frozen case order, decoder rows, predictor rows, and the row spans saved for every step.
type Case = (&'static str, usize, usize, &'static [(usize, usize)]);
const CASES: [Case; 7] = [
    ("short", 161, 6, &[(0, 32), (129, 161)]),
    ("window", 2367, 7, &[(2032, 2064), (2335, 2367)]),
    (
        "long",
        17167,
        7,
        &[(8192, 8224), (16368, 16400), (17135, 17167)],
    ),
    ("image", 164, 6, &[(132, 164)]),
    ("video", 181, 6, &[(149, 181)]),
    ("tool", 729, 6, &[(697, 729)]),
    ("schema", 215, 10, &[(183, 215)]),
];
/// The projections of one layer in the order that the decoder runs them.
const PROJECTIONS: [&str; 8] = ["q", "k", "v", "gate", "o", "mlp_gate", "up", "down"];

/// The module of each projection, as an adapter names it.
const MODULES: [&str; 8] = [
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.gate_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
];
/// What an adapted projection computes, in this order.
const PLANES: [&str; 4] = ["h", "base", "residual", "adapted"];

/// Which adapter the model has. It decides the saved rows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Lora {
    /// Eight targets in layers 0 and 51.
    Fixture,
    /// All 416 targets. Only the rows of [`EVERY_LAYER`] are saved, in each layer.
    Full,
}

/// The rows saved for this layer of this case.
fn spans(case: usize, layer: usize, lora: Option<Lora>) -> Option<&'static [(usize, usize)]> {
    if LAYERS.contains(&layer) && lora != Some(Lora::Full) {
        Some(CASES[case].3)
    } else {
        (case == 0).then_some(EVERY_LAYER)
    }
}

struct Steps {
    root: PathBuf,
    case: usize,
    rows: [usize; NUM_LAYERS],
    layer: Option<usize>,
    chunk: usize,
    weighted: usize,
    projections: usize,
    /// The model has this adapter, and [`projected`] sees the result of each projection.
    lora: Option<Lora>,
    finished: usize,
    /// The planes of the projection that runs now.
    planes: Vec<(&'static str, Array)>,
    adapted: usize,
    /// The factors of each target as the first product multiplied them, and whether the other kernel had the same.
    factors: BTreeMap<String, (Array, bool)>,
    /// The matrices are BF16, so no INT4 observer sees them.
    dense: bool,
    /// The last weighted norm, which the next projections read.
    normed: Option<Array>,
    /// The decoder has just finished a predictor row, so its final norm and head follow.
    head: bool,
    /// The last frozen row has its logits. Later passes of the same case save nothing.
    done: bool,
}

thread_local! {
    static STEPS: RefCell<Option<Steps>> = const { RefCell::new(None) };
}

/// Save the steps of this case while `forward` runs its ordinary prefill and forced rows.
pub(crate) fn capture(case: &str, root: &Path, forward: impl FnOnce()) {
    run(case, root, None, false, forward);
}

/// [`capture`] for a model with an adapter. Returns the number of adapted projections in its last pass.
pub(crate) fn capture_lora(
    case: &str,
    root: &Path,
    lora: Lora,
    dense: bool,
    forward: impl FnOnce(),
) -> usize {
    run(case, root, Some(lora), dense, forward)
}

fn run(case: &str, root: &Path, lora: Option<Lora>, dense: bool, forward: impl FnOnce()) -> usize {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            observe_projections(None);
            STEPS.take();
        }
    }
    let case = CASES.iter().position(|(name, ..)| *name == case).unwrap();
    let mut steps = Steps::new(case, root.to_path_buf());
    (steps.lora, steps.dense) = (lora, dense);
    assert!(STEPS.replace(Some(steps)).is_none());
    let _reset = Reset;
    forward();
    STEPS.with_borrow(|steps| {
        let steps = steps.as_ref().unwrap();
        assert!(steps.done, "incomplete step capture");
        assert!(
            steps.factors.values().all(|(_, both)| *both),
            "a target ran in one product kernel only"
        );
        steps.adapted
    })
}

impl Steps {
    fn new(case: usize, root: PathBuf) -> Self {
        Self {
            root,
            case,
            rows: [0; NUM_LAYERS],
            layer: None,
            chunk: 0,
            weighted: 0,
            projections: 0,
            lora: None,
            finished: 0,
            planes: Vec::new(),
            adapted: 0,
            factors: BTreeMap::new(),
            dense: false,
            normed: None,
            head: false,
            done: false,
        }
    }

    /// A factor as a product multiplies it. The prompt product has `[in, rank]` and `[rank, out]`, the
    /// fixed-order one of single rows has them transposed. Both must have the same FP32 values: the tests of
    /// a prompt row are too wide to refuse factors in BF16.
    fn factor(&mut self, name: String, data: &Array) {
        assert_eq!(data.dtype(), Dtype::Float32, "{name}: a rounded factor");
        let Some((first, both)) = self.factors.get_mut(&name) else {
            self.factors.insert(name, (data.clone(), false));
            return;
        };
        let transposed = data.shape() != first.shape();
        let data = if transposed { data.t() } else { data.clone() };
        assert!(
            data.array_eq(&*first, false).unwrap().item::<bool>(),
            "{name}: the two kernels multiply different factors"
        );
        *both |= transposed;
    }

    /// Whether the steps of this layer are saved.
    fn start(&mut self, index: usize, chunk: usize) -> bool {
        assert!(!self.head && self.layer.replace(index).is_none());
        (self.chunk, self.weighted, self.projections) = (chunk, 0, 0);
        self.finished = 0;
        if index == 0 {
            self.adapted = 0;
        }
        self.saves(index)
    }

    fn saves(&self, layer: usize) -> bool {
        spans(self.case, layer, self.lora).is_some()
    }

    /// Whether the output head is saved next.
    fn end(&mut self) -> bool {
        let layer = self.layer.take().unwrap();
        self.rows[layer] += self.chunk;
        let (_, total, predictors, _) = CASES[self.case];
        assert!(self.rows[layer] <= total);
        // Earlier prompt pieces also reach the head, but nothing reads their logits.
        self.head = layer + 1 == NUM_LAYERS && self.rows[layer] > total - predictors;
        self.head
    }

    fn end_head(&mut self) {
        assert!(std::mem::take(&mut self.head));
        let total = CASES[self.case].1;
        if self.rows[NUM_LAYERS - 1] == total {
            assert_eq!(self.rows, [total; NUM_LAYERS]);
            self.done = true;
        }
    }

    /// The parts of this layer's chunk to save, as start and stop.
    fn parts(&self, key: &str) -> Vec<(usize, usize)> {
        let layer = self.layer.unwrap();
        let first = self.rows[layer];
        let last = first + self.chunk;
        // Attention reads every earlier key and value.
        let history = [(0, CASES[self.case].1)];
        let spans = match (spans(self.case, layer, self.lora), key) {
            (Some(_), "k_rope" | "v" | "kv_codes" | "kv_meta") => &history,
            (Some(spans), _) => spans,
            (None, _) => return Vec::new(),
        };
        spans
            .iter()
            .map(|&(start, stop)| (start.max(first), stop.min(last)))
            .filter(|(start, stop)| start < stop)
            .map(|(start, stop)| (start - first, stop - first))
            .collect()
    }

    /// `tensor` holds the rows of this chunk, one after the other.
    fn save(&self, key: &str, tensor: &Array) {
        for (start, stop) in self.parts(key) {
            let rows = tensor.reshape(&[self.chunk as i32, -1]).unwrap();
            let part = rows.try_index(start as i32..stop as i32).unwrap();
            self.append(&format!("{}.{key}", self.layer.unwrap()), &part);
        }
    }

    /// The input or the output of a projection that no other hook saves.
    fn result(&self, key: &str, x: &Array, y: &Array) {
        match key {
            // The attention hook saves the V that attention reads.
            "v" => {}
            // The norm hook saves the values that the next norm reads.
            "o" => self.save("o_in", x),
            "down" => self.save("down_in", x),
            _ => self.save(key, y),
        }
    }

    /// Append, because a span can cross prefill pieces and forced rows.
    fn append(&self, name: &str, tensor: &Array) {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.root.join(format!("{}.{name}", CASES[self.case].0)))
            .unwrap()
            .write_all(&bytes(tensor))
            .unwrap();
    }
}

fn bytes(tensor: &Array) -> Vec<u8> {
    let data = contiguous(tensor).unwrap();
    data.eval().unwrap();
    match data.dtype() {
        Dtype::Bfloat16 => data
            .as_slice::<bf16>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        Dtype::Float16 => data
            .as_slice::<f16>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        Dtype::Float32 => data
            .as_slice::<f32>()
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect(),
        Dtype::Uint8 => data.as_slice::<u8>().to_vec(),
        other => panic!("unexpected capture dtype {other:?}"),
    }
}

/// A value that the decoder holds in FP32 but that has `dtype` precision, without loss.
fn narrow(tensor: &Array, dtype: Dtype) -> Array {
    let small = tensor.as_dtype(dtype).unwrap();
    let back = small.as_dtype(tensor.dtype()).unwrap();
    assert!(back.array_eq(tensor, false).unwrap().item::<bool>());
    small
}

fn with(f: impl FnOnce(&mut Steps)) {
    STEPS.with_borrow_mut(|slot| {
        if let Some(steps) = slot.as_mut().filter(|steps| steps.layer.is_some()) {
            f(steps);
        }
    });
}

pub(super) fn start(index: usize, x: &Array) {
    STEPS.with_borrow_mut(|slot| {
        if let Some(steps) = slot.as_mut().filter(|steps| !steps.done) {
            assert_eq!(x.shape()[0], 1);
            if steps.start(index, x.shape()[1] as usize) {
                observe_projections(Some(projection));
            }
        }
    });
}

pub(super) fn end(tap: &Array) {
    with(|steps| {
        if steps.saves(steps.layer.unwrap()) {
            let count = |runs| if runs { PROJECTIONS.len() } else { 0 };
            assert_eq!(
                (steps.weighted, steps.projections, steps.finished),
                (4, count(!steps.dense), count(steps.lora.is_some()))
            );
            assert!(steps.planes.is_empty());
            steps.save("tap", tap);
            observe_projections(None);
        }
        if steps.end() {
            observe_projections(Some(projection));
        }
    });
}

pub(super) fn weighted(x: &Array, y: &Array) {
    with(|steps| {
        let (input, output) = [
            ("input", "norm"),
            ("o", "post_attn"),
            ("residual", "pre_ff"),
            ("down", "post_ff"),
        ][steps.weighted];
        steps.weighted += 1;
        steps.save(input, x);
        steps.save(output, y);
        steps.normed = Some(y.clone());
    });
}

/// Q or K after its RMSNorm, before the query scale and RoPE.
pub(super) fn heads(key: &str, y: &Array) {
    with(|steps| steps.save(key, y));
}

/// `k` and `v` end with the rows of this chunk. Their earlier rows are already saved.
pub(super) fn attention(q: &Array, k: &Array, v: &Array, out: &Array) {
    with(|steps| {
        for (key, tensor) in [("q_rope", q), ("k_rope", k), ("v", v), ("attention", out)] {
            steps.save(key, &last_rows(tensor, steps.chunk));
        }
    });
}

/// The packed global K and V bytes of this chunk, in token-major order.
pub(super) fn pack(cache: impl FnOnce() -> crate::Result<Option<(Array, Array)>>) {
    with(|steps| {
        let (codes, metadata) = cache().unwrap().unwrap();
        for (key, tensor) in [("kv_codes", codes), ("kv_meta", metadata)] {
            steps.save(key, &last_rows(&tensor, steps.chunk));
        }
    });
}

/// The last `rows` tokens of `[1, heads, tokens, width]`, as `[1, rows, heads, width]`.
fn last_rows(tensor: &Array, rows: usize) -> Array {
    let first = tensor.shape()[2] - rows as i32;
    tensor
        .try_index((.., .., first.., ..))
        .unwrap()
        .transpose_axes(&[0, 2, 1, 3])
        .unwrap()
}

/// The input of the final norm is the last layer's output. Only its result is saved.
pub(in crate::models::llama) fn final_norm(y: &Array) {
    STEPS.with_borrow_mut(|slot| {
        if let Some(steps) = slot.as_mut().filter(|steps| steps.head) {
            steps.append("head.norm", y);
            steps.normed = Some(y.clone());
            if steps.dense {
                // No observer sees a dense head. Its output is checked from the logits.
                steps.end_head();
            }
        }
    });
}

/// One plane of an adapted projection. It belongs to the next result that [`projected`] sees.
pub(crate) fn peft(target: &str, plane: &str, data: &Array) {
    with(|steps| {
        let layer = steps.layer.unwrap();
        if steps.lora.is_none() || !steps.saves(layer) {
            return;
        }
        let module = MODULES[steps.finished];
        assert_eq!(
            target,
            format!("model.language_model.layers.{layer}.{module}")
        );
        if matches!(plane, "a" | "b") {
            return steps.factor(format!("{target}.{plane}"), data);
        }
        let Some(plane) = PLANES.into_iter().find(|name| *name == plane) else {
            assert_eq!(plane, "input");
            return;
        };
        assert_eq!(plane, PLANES[steps.planes.len()]);
        let dtype = match plane {
            "h" | "residual" => Dtype::Float32,
            _ => Dtype::Bfloat16,
        };
        assert_eq!(data.dtype(), dtype);
        steps.planes.push((plane, data.clone()));
    });
}

/// The result of a projection as the next step reads it, with its adapter if it has one.
pub(in crate::models::llama) fn projected(x: &Array, y: &Array) {
    with(|steps| {
        if steps.lora.is_none() || !steps.saves(steps.layer.unwrap()) {
            return;
        }
        let key = PROJECTIONS[steps.finished];
        steps.finished += 1;
        if !matches!(key, "o" | "down") {
            reads(x, steps.normed.as_ref().unwrap());
        }
        let planes = std::mem::take(&mut steps.planes);
        if !planes.is_empty() {
            assert_eq!(planes.len(), PLANES.len());
            steps.adapted += 1;
        }
        for (plane, tensor) in &planes {
            steps.save(&format!("{key}.{plane}"), tensor);
        }
        steps.result(key, x, y);
    });
}

/// W4A16 multiplies `x` itself, so a projection of a norm must read the norm that was saved.
fn reads(x: &Array, saved: &Array) {
    assert_eq!(
        (x.dtype(), saved.dtype()),
        (Dtype::Bfloat16, Dtype::Bfloat16)
    );
    let saved = saved.reshape(x.shape()).unwrap();
    assert!(
        x.array_eq(&saved, false).unwrap().item::<bool>(),
        "a projection read another input than the saved norm"
    );
}

/// The codes and scale that this projection multiplies, not a recomputation. W4A16 has neither.
fn projection(weight: &Packed, x: &Array, quantized: Option<[&Array; 2]>, y: &Array) {
    STEPS.with_borrow_mut(|slot| {
        let steps = slot.as_mut().unwrap();
        // Every code from -127 to 127 is exact in BF16.
        let quantized = quantized.map(|[codes, scale]| {
            [
                ("codes", narrow(codes, Dtype::Bfloat16)),
                ("scale", narrow(scale, Dtype::Float16)),
            ]
        });
        if quantized.is_none()
            && (steps.head || !matches!(PROJECTIONS[steps.projections], "o" | "down"))
        {
            reads(x, steps.normed.as_ref().unwrap());
        }
        let quantized = quantized.iter().flatten();
        if steps.head {
            for (part, tensor) in quantized {
                steps.append(&format!("head.{part}"), tensor);
            }
            observe_projections(None);
            return steps.end_head();
        }
        let key = PROJECTIONS[steps.projections];
        steps.projections += 1;
        assert!(!matches!(key, "k" | "v") || weight.shape()[0] == KV as i32);
        for (part, tensor) in quantized {
            steps.save(&format!("{key}.{part}"), tensor);
        }
        // With an adapter, `y` is only the base. [`projected`] saves the result.
        if steps.lora.is_none() {
            steps.result(key, x, y);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        models::llama::{glimmer_row_choice, Architecture, CausalLm, Stack},
        primitives::{nn::to_f32_host, rope::Rope, ContiguousKvCache},
    };
    use core_llm::glimmer::{
        self as g,
        int4::Execution,
        source::{Kv, Mode},
        HEAD_DIM as D,
    };
    use mlx_layers::{NativeProjection, Projection};

    /// Every layer sees one forward of `rows` rows. Returns whether the head follows.
    fn forward(steps: &mut Steps, rows: usize, saved: &mut BTreeMap<usize, [usize; 2]>) -> bool {
        let mut head = false;
        for layer in 0..NUM_LAYERS {
            assert_eq!(
                steps.start(layer, rows),
                LAYERS.contains(&layer) || steps.case == 0
            );
            let counts = saved.entry(layer).or_default();
            for (count, key) in counts.iter_mut().zip(["tap", "v"]) {
                *count += steps.parts(key).iter().map(|(a, b)| b - a).sum::<usize>();
            }
            head = steps.end();
            assert!(!head || layer + 1 == NUM_LAYERS);
        }
        head
    }

    #[test]
    fn every_layer_and_every_predictor_row_is_captured_once() {
        for (case, (_, total, predictors, spans)) in CASES.into_iter().enumerate() {
            let mut steps = Steps::new(case, PathBuf::new());
            let mut saved = BTreeMap::new();
            // The first piece of a prompt reaches the head, but it is not a predictor row.
            assert!(!forward(&mut steps, total - predictors, &mut saved));
            for row in 1..=predictors {
                assert!(forward(&mut steps, 1, &mut saved));
                assert!(!steps.done);
                steps.end_head();
                assert_eq!(steps.done, row == predictors);
            }
            for (layer, counts) in saved {
                let rows = |spans: &[(usize, usize)]| spans.iter().map(|(a, b)| b - a).sum();
                let expected = match (LAYERS.contains(&layer), case) {
                    (true, _) => [rows(spans), total],
                    (false, 0) => [rows(EVERY_LAYER), total],
                    (false, _) => [0, 0],
                };
                assert_eq!(counts, expected, "case {case} layer {layer}");
            }
        }
    }

    #[test]
    fn rows_are_saved_in_token_order_and_across_pieces() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let root = tempfile::tempdir().unwrap();
            let mut steps = Steps::new(0, root.path().to_path_buf());
            // Two heads, three values each: value = 100 * token + 10 * head + lane.
            let cached = |tokens: std::ops::Range<i32>| {
                let data: Vec<f32> = (0..2)
                    .flat_map(|h| tokens.clone().map(move |t| (h, t)))
                    .flat_map(|(h, t)| (0..3).map(move |i| (100 * t + 10 * h + i) as f32))
                    .collect();
                Array::from_slice(&data, &[1, 2, tokens.len() as i32, 3])
                    .as_dtype(Dtype::Float16)
                    .unwrap()
            };
            // The second piece sees a window that has already dropped token 0.
            for (rows, held) in [(20, 0..20), (13, 1..33)] {
                steps.start(0, rows);
                for key in ["v", "tap"] {
                    steps.save(key, &last_rows(&cached(held.clone()), rows));
                }
                steps.end();
            }
            for (key, rows) in [("v", 33), ("tap", 32)] {
                let expected: Vec<u8> = (0..rows)
                    .flat_map(|t| {
                        (0..2).flat_map(move |h| (0..3).map(move |i| 100 * t + 10 * h + i))
                    })
                    .flat_map(|v| f16::from_f32(v as f32).to_le_bytes())
                    .collect();
                let saved = std::fs::read(root.path().join(format!("short.0.{key}"))).unwrap();
                assert_eq!(saved, expected, "{key}");
            }
        });
    }

    #[test]
    #[should_panic(expected = "back.array_eq")]
    fn a_scale_that_fp16_cannot_hold_is_refused() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            narrow(&Array::from_f32(1. / 3.), Dtype::Float16)
        });
    }

    #[test]
    #[should_panic(expected = "another input than the saved norm")]
    fn another_input_than_the_saved_norm_is_refused() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let norm = |last: f32| {
                let data = [1., 2., last].map(bf16::from_f32);
                Array::from_slice(&data, &[1, 1, 3])
            };
            reads(&norm(3.), &norm(3.));
            reads(&norm(3.), &norm(3.015625));
        });
    }

    #[test]
    #[should_panic(expected = "self_attn.q_proj")]
    fn a_plane_of_another_projection_is_refused() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            capture_lora("short", Path::new(""), Lora::Full, true, || {
                start(0, &Array::zeros::<bf16>(&[1, 156, 1]).unwrap());
                let h = Array::zeros::<f32>(&[1, 156, 1]).unwrap();
                peft("model.language_model.layers.0.self_attn.k_proj", "h", &h);
            });
        });
    }

    /// The factors of the prompt product, then those of the fixed-order one.
    fn kernels(prompt: &Array, fixed: &Array) -> bool {
        let mut steps = Steps::new(0, PathBuf::new());
        steps.factor("a".into(), prompt);
        steps.factor("a".into(), prompt);
        assert!(!steps.factors["a"].1);
        steps.factor("a".into(), &fixed.t());
        steps.factors["a"].1
    }

    fn factor(last: f32) -> Array {
        Array::from_slice(&[0.1f32, 0.2, last], &[3, 1])
    }

    #[test]
    fn both_kernels_with_the_same_fp32_factor_pass() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            assert!(kernels(&factor(0.3), &factor(0.3)));
        });
    }

    #[test]
    #[should_panic(expected = "a rounded factor")]
    fn a_bf16_factor_of_the_prompt_product_is_refused() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let rounded = factor(0.3).as_dtype(Dtype::Bfloat16).unwrap();
            kernels(&rounded, &factor(0.3));
        });
    }

    #[test]
    #[should_panic(expected = "different factors")]
    fn an_fp32_copy_of_a_rounded_factor_is_refused() {
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let rounded = factor(0.3).as_dtype(Dtype::Bfloat16).unwrap();
            kernels(&rounded.as_dtype(Dtype::Float32).unwrap(), &factor(0.3));
        });
    }

    #[test]
    fn the_full_adapter_saves_the_same_rows_of_every_layer() {
        for layer in 0..NUM_LAYERS {
            assert_eq!(spans(0, layer, Some(Lora::Full)), Some(EVERY_LAYER));
            assert_eq!(spans(1, layer, Some(Lora::Full)), None);
            for case in 0..CASES.len() {
                assert_eq!(
                    spans(case, layer, Some(Lora::Fixture)),
                    spans(case, layer, None)
                );
            }
        }
    }

    /// Rank 2 factors, observed as the loader observes them.
    fn adapted(p: Projection, layer: usize, module: usize) -> crate::Result<Projection> {
        let [n, k] = match &p {
            Projection::Dense { weight, .. } => [weight.shape()[0], weight.shape()[1]],
            Projection::Native(NativeProjection::GlimmerInt4(p)) => [p.shape()[0], p.shape()[1]],
            _ => panic!("unexpected stand-in"),
        };
        let factor = |shape: &[i32], part: usize| {
            let key = mlx_rs::random::key((1000 * layer + 10 * module + part) as u64)?;
            mlx_rs::random::uniform::<_, f32>(-0.05, 0.05, shape, Some(&key))
        };
        let mut linear = p.to_adaptable_linear()?;
        linear.push_peft_lora_fp32(factor(&[k, 2], 1)?, factor(&[2, n], 2)?, 1.5);
        linear.observe_peft(
            format!("model.language_model.layers.{layer}.{}", MODULES[module]),
            crate::provider::glimmer_draft_proof::peft_observe,
        );
        Ok(Projection::Adapted(Box::new(linear)))
    }

    /// 52 layers with full-size heads and random operands, 256 values wide.
    fn small(mode: Mode, lora: bool) -> crate::Result<CausalLm> {
        const HIDDEN: i32 = 256;
        let mut seed = 0;
        let mut int4 = |[n, k]: [i32; 2]| {
            let Mode::Int4 { activation, .. } = mode else {
                seed += 1;
                let key = mlx_rs::random::key(seed)?;
                let x = mlx_rs::random::normal::<f32>(&[n, k], None, None, Some(&key))?;
                let weight = x.multiply(Array::from_f32(0.05))?;
                return Ok(Projection::Dense {
                    weight: weight.as_dtype(Dtype::Bfloat16)?,
                    bias: None,
                });
            };
            glimmer_row_choice::int4(activation, [n, k], |shape, dtype| {
                seed += 1;
                let key = mlx_rs::random::key(seed)?;
                let x = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?;
                let small = Array::from_f32(if dtype == Dtype::Float16 { 0.01 } else { 1. });
                Ok(x.multiply(small)?.as_dtype(dtype)?)
            })
            .map(|p| Projection::Native(NativeProjection::GlimmerInt4(Box::new(p))))
        };
        let (q, kv, mlp) = (4096, KV as i32, 512);
        let mut layers = Vec::new();
        for (index, window) in windows().into_iter().enumerate() {
            let projections = [
                int4([q, HIDDEN])?,
                int4([kv, HIDDEN])?,
                int4([kv, HIDDEN])?,
                int4([q, HIDDEN])?,
                int4([HIDDEN, q])?,
                int4([mlp, HIDDEN])?,
                int4([mlp, HIDDEN])?,
                int4([HIDDEN, mlp])?,
            ];
            let projections = if lora {
                let mut module = 0;
                projections.map(|p| {
                    module += 1;
                    adapted(p, index, module - 1).unwrap()
                })
            } else {
                projections
            };
            let dims = [g::NUM_HEADS as i32, g::KV_HEADS as i32, D as i32, HIDDEN];
            layers.push(glimmer_row_choice::layer(
                Some(mode),
                projections,
                dims,
                window,
            )?);
        }
        let mut model = crate::provider::tests::synthetic_causal_model(HIDDEN, 1, 32, 2, D as i32);
        model.lm_head = Some(int4([model.cfg.vocab_size, HIDDEN])?);
        model.cfg.architecture = Architecture::Glimmer;
        model.cfg.num_layers = NUM_LAYERS;
        model.final_softcap = Some(20.);
        model.rope = Rope::glimmer(D as i32, g::ROPE_THETA as f32)?;
        model.rope_dtype = Dtype::Float32;
        model.stack = Stack::Resident(layers);
        model.glimmer_mode = Some(mode);
        Ok(model)
    }

    fn windows() -> Vec<Option<i32>> {
        let window = |i: usize| (i % 4 != 3).then_some(g::SLIDING_WINDOW as i32);
        (0..NUM_LAYERS).map(window).collect()
    }

    /// Two prompt pieces and five one-token steps of the short case, and a step after its last frozen
    /// row: taps and logits.
    fn short(model: &CausalLm) -> Vec<Vec<f32>> {
        let kv = model.glimmer_mode.unwrap().kv(g::Attention::Global);
        let mut cache = match kv {
            Kv::Int4 => ContiguousKvCache::glimmer_int4_windows(windows()),
            _ => ContiguousKvCache::with_windows(windows()),
        };
        let ids = |rows: std::ops::Range<i32>| {
            let ids: Vec<i32> = rows.map(|i| i % 32).collect();
            Array::from_slice(&ids, &[1, ids.len() as i32])
        };
        let mut out = Vec::new();
        for rows in [0..100, 100..156] {
            let tile = (
                model.embed(&ids(rows.clone())).unwrap(),
                rows.start as usize,
            );
            let pieces = model.forward_tapped_tiles(vec![tile], &mut cache, &[1, 51], Some(1));
            let (taps, logits) = pieces.unwrap().pop().unwrap();
            out.extend([taps, logits]);
        }
        for i in 156..162 {
            let step =
                model.forward_tapped(&ids(i..i + 1), &mut cache, i, &[1, 51], Some(1), false);
            let (taps, logits) = step.unwrap();
            out.extend([taps, logits]);
        }
        out.iter().map(|a| to_f32_host(a).unwrap()).collect()
    }

    /// The ordinary decoder reaches every step, and no output moves while they are saved. Local
    /// layers take the dense attention that BF16 KV takes everywhere, global ones the packed one.
    ///
    /// This is the only registered test of the capture, so it also runs the nine above.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_decoder_writes_every_step_and_keeps_its_output() {
        crate::glimmer_app_build::require();
        every_layer_and_every_predictor_row_is_captured_once();
        rows_are_saved_in_token_order_and_across_pieces();
        assert!(std::panic::catch_unwind(a_scale_that_fp16_cannot_hold_is_refused).is_err());
        assert!(std::panic::catch_unwind(another_input_than_the_saved_norm_is_refused).is_err());
        assert!(std::panic::catch_unwind(a_plane_of_another_projection_is_refused).is_err());
        both_kernels_with_the_same_fp32_factor_pass();
        assert!(std::panic::catch_unwind(a_bf16_factor_of_the_prompt_product_is_refused).is_err());
        assert!(std::panic::catch_unwind(an_fp32_copy_of_a_rounded_factor_is_refused).is_err());
        the_full_adapter_saves_the_same_rows_of_every_layer();
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            let int4 = |activation, kv| Mode::Int4 { activation, kv };
            for (mode, lora) in [
                (int4(Execution::W4A8, Kv::Int4), None),
                (int4(Execution::W4A16, Kv::Int4), None),
                (int4(Execution::W4A16, Kv::Bf16), None),
                (int4(Execution::W4A8, Kv::Int4), Some(Lora::Fixture)),
                (int4(Execution::W4A8, Kv::Int4), Some(Lora::Full)),
                (Mode::Bf16, Some(Lora::Fixture)),
                (Mode::Bf16, Some(Lora::Full)),
            ] {
                let model = small(mode, lora.is_some()).unwrap();
                let kv = mode.kv(g::Attention::Global);
                let quantized = matches!(
                    mode,
                    Mode::Int4 {
                        activation: Execution::W4A8,
                        ..
                    }
                );
                let ordinary = short(&model);
                let root = tempfile::tempdir().unwrap();
                let forward = || assert_eq!(short(&model), ordinary);
                match lora {
                    None => capture("short", root.path(), forward),
                    Some(lora) => {
                        let dense = mode == Mode::Bf16;
                        let adapted = capture_lora("short", root.path(), lora, dense, forward);
                        assert_eq!(adapted, 8 * NUM_LAYERS);
                    }
                }
                let size = |name: &str| {
                    let path = root.path().join(format!("short.{name}"));
                    std::fs::metadata(path).unwrap().len() as usize
                };
                let hidden = 256;
                let widths = [
                    ("input", hidden),
                    ("norm", hidden),
                    ("q", 4096),
                    ("k", KV),
                    ("q_norm", 4096),
                    ("k_norm", KV),
                    ("q_rope", 4096),
                    ("attention", 4096),
                    ("gate", 4096),
                    ("o_in", 4096),
                    ("o", hidden),
                    ("post_attn", hidden),
                    ("residual", hidden),
                    ("pre_ff", hidden),
                    ("mlp_gate", 512),
                    ("up", 512),
                    ("down_in", 512),
                    ("down", hidden),
                    ("post_ff", hidden),
                    ("tap", hidden),
                ];
                let mut files = if quantized { 3 } else { 1 };
                for layer in 0..NUM_LAYERS {
                    let full = lora == Some(Lora::Full);
                    let rows = if LAYERS.contains(&layer) && !full {
                        64
                    } else {
                        8
                    };
                    if lora.is_some() {
                        let outputs = [4096, KV, KV, 4096, hidden, 512, 512, hidden];
                        for (key, width) in PROJECTIONS.into_iter().zip(outputs) {
                            for (plane, bytes) in [
                                ("h", 8),
                                ("residual", 4 * width),
                                ("base", 2 * width),
                                ("adapted", 2 * width),
                            ] {
                                assert_eq!(size(&format!("{layer}.{key}.{plane}")), rows * bytes);
                            }
                        }
                        files += 4 * PROJECTIONS.len();
                    }
                    let inputs = [("o", 4096), ("down", 512)];
                    for (key, width) in widths {
                        assert_eq!(size(&format!("{layer}.{key}")), 2 * rows * width, "{key}");
                    }
                    for key in PROJECTIONS.into_iter().filter(|_| quantized) {
                        let width = inputs
                            .iter()
                            .find(|(k, _)| *k == key)
                            .map_or(hidden, |v| v.1);
                        assert_eq!(size(&format!("{layer}.{key}.codes")), 2 * rows * width);
                        assert_eq!(size(&format!("{layer}.{key}.scale")), 2 * rows);
                    }
                    for key in ["k_rope", "v"] {
                        assert_eq!(size(&format!("{layer}.{key}")), 2 * 161 * KV);
                    }
                    files += widths.len() + 2 + if quantized { 2 * PROJECTIONS.len() } else { 0 };
                    if layer % 4 == 3 && kv == Kv::Int4 {
                        assert_eq!(size(&format!("{layer}.kv_codes")), 161 * 256);
                        assert_eq!(size(&format!("{layer}.kv_meta")), 161 * 64);
                        files += 2;
                    }
                }
                for (key, width) in [("norm", hidden), ("codes", hidden), ("scale", 1)]
                    .into_iter()
                    .filter(|(key, _)| quantized || *key == "norm")
                {
                    assert_eq!(size(&format!("head.{key}")), 2 * 6 * width);
                }
                assert_eq!(std::fs::read_dir(root.path()).unwrap().count(), files);
                // The last saved output is the tapped row before the extra step.
                let tap = std::fs::read(root.path().join("short.51.tap")).unwrap();
                let last: Vec<u8> = ordinary[ordinary.len() - 4][hidden..]
                    .iter()
                    .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
                    .collect();
                assert_eq!(tap[tap.len() - last.len()..], last);
            }
            crate::model_inference_device::record_model_inference_device();
        });
        println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::glimmer_components::steps::tests::the_decoder_writes_every_step_and_keeps_its_output");
    }
}
