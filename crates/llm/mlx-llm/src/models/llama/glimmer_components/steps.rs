//! INT4 decoder operands for the MLX own-input step diagnostic (SW-7687). It copies
//! selected rows of one frozen case, in the files that the Candle capture writes, and
//! changes no operand. See `quant_native.md`.
use super::KV;
use crate::primitives::nn::contiguous;
use core_llm::glimmer::NUM_LAYERS;
use half::{bf16, f16};
use mlx_layers::glimmer_int4::{observe_projections, Packed};
use mlx_rs::{ops::indexing::TryIndexOp, Array, Dtype};
use std::{
    cell::RefCell,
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

/// The rows saved for this layer of this case.
fn spans(case: usize, layer: usize) -> Option<&'static [(usize, usize)]> {
    if LAYERS.contains(&layer) {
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
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            observe_projections(None);
            STEPS.take();
        }
    }
    let case = CASES.iter().position(|(name, ..)| *name == case).unwrap();
    assert!(STEPS
        .replace(Some(Steps::new(case, root.to_path_buf())))
        .is_none());
    let _reset = Reset;
    forward();
    STEPS.with_borrow(|steps| assert!(steps.as_ref().unwrap().done, "incomplete step capture"));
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
            normed: None,
            head: false,
            done: false,
        }
    }

    /// Whether the steps of this layer are saved.
    fn start(&mut self, index: usize, chunk: usize) -> bool {
        assert!(!self.head && self.layer.replace(index).is_none());
        (self.chunk, self.weighted, self.projections) = (chunk, 0, 0);
        spans(self.case, index).is_some()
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
        let spans = match (spans(self.case, layer), key) {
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
        if spans(steps.case, steps.layer.unwrap()).is_some() {
            assert_eq!((steps.weighted, steps.projections), (4, PROJECTIONS.len()));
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
        }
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
        match key {
            // The attention hook saves the V that attention reads.
            "v" => {}
            // The norm hook saves the values that the next norm reads.
            "o" => steps.save("o_in", x),
            "down" => steps.save("down_in", x),
            _ => steps.save(key, y),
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
    use std::collections::BTreeMap;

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

    /// 52 INT4 layers with full-size heads and random operands, 256 values wide.
    fn small(activation: Execution, kv: Kv) -> crate::Result<CausalLm> {
        const HIDDEN: i32 = 256;
        let mode = Mode::Int4 { activation, kv };
        let mut seed = 0;
        let mut int4 = |[n, k]: [i32; 2]| {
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
        for window in windows() {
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
        let mut cache = ContiguousKvCache::glimmer_int4_windows(windows());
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
    /// This is the only registered test of the capture, so it also runs the four above.
    #[test]
    #[ignore = "model inference; explicit model-proof workflow"]
    fn the_decoder_writes_every_step_and_keeps_its_output() {
        crate::glimmer_app_build::require();
        every_layer_and_every_predictor_row_is_captured_once();
        rows_are_saved_in_token_order_and_across_pieces();
        assert!(std::panic::catch_unwind(a_scale_that_fp16_cannot_hold_is_refused).is_err());
        assert!(std::panic::catch_unwind(another_input_than_the_saved_norm_is_refused).is_err());
        mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
            for (activation, kv) in [
                (Execution::W4A8, Kv::Int4),
                (Execution::W4A16, Kv::Int4),
                (Execution::W4A16, Kv::Bf16),
            ] {
                let model = small(activation, kv).unwrap();
                let quantized = activation == Execution::W4A8;
                let ordinary = short(&model);
                let root = tempfile::tempdir().unwrap();
                capture("short", root.path(), || assert_eq!(short(&model), ordinary));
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
                    let rows = if LAYERS.contains(&layer) { 64 } else { 8 };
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
