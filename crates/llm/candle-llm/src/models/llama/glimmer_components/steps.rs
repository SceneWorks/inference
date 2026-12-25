//! W4A8 decoder operands for the own-input step check (SW-7687). The sealed
//! plan's policy enables it. It copies selected rows of the ordinary frozen
//! cases and changes no operand. See `quant_native.md`.
use super::{save_tensor, DType, Tensor, TEXT_LAYERS};
use candle_layers::glimmer_int4::w4a8_witness;
use std::{
    path::PathBuf,
    sync::{LazyLock, Mutex},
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
    rows: [usize; TEXT_LAYERS],
    layer: Option<usize>,
    chunk: usize,
    weighted: usize,
    unscaled: usize,
    /// The decoder has just finished a predictor row, so its final norm and head follow.
    head: bool,
}

// One process-wide capture: requests after the last frozen case save nothing.
static STEPS: LazyLock<Mutex<Option<Steps>>> = LazyLock::new(|| Mutex::new(from_plan()));

pub(super) fn capturing() -> bool {
    STEPS.lock().unwrap().is_some()
}

fn from_plan() -> Option<Steps> {
    let file = std::fs::File::open(std::env::var_os("GLIMMER_QUANT_NATIVE_PLAN")?).unwrap();
    let plan: serde_json::Value = serde_json::from_reader(file).unwrap();
    let policy = plan["request"]["policy"].as_str().unwrap();
    if !policy.starts_with("glimmer-w4a8-steps-gpu") {
        return None;
    }
    let output = PathBuf::from(std::env::var_os("GLIMMER_QUANT_NATIVE_OUTPUT").unwrap());
    let root = output.join("steps");
    std::fs::create_dir(&root).unwrap();
    Some(Steps::new(root))
}

impl Steps {
    fn new(root: PathBuf) -> Self {
        Self {
            root,
            case: 0,
            rows: [0; TEXT_LAYERS],
            layer: None,
            chunk: 0,
            weighted: 0,
            unscaled: 0,
            head: false,
        }
    }

    /// Whether the projections of this layer are observed.
    fn start(&mut self, index: usize) -> bool {
        assert!(!self.head && self.layer.replace(index).is_none());
        (self.chunk, self.weighted, self.unscaled) = (0, 0, 0);
        spans(self.case, index).is_some()
    }

    /// Whether the output head is observed next.
    fn end(&mut self) -> bool {
        let layer = self.layer.take().unwrap();
        assert_eq!((self.weighted, self.unscaled), (4, 2));
        self.rows[layer] += self.chunk;
        let (_, total, predictors, _) = CASES[self.case];
        assert!(self.rows[layer] <= total);
        // Earlier prompt tiles also reach the head, but nothing reads their logits.
        self.head = layer + 1 == TEXT_LAYERS && self.rows[layer] > total - predictors;
        self.head
    }

    /// The input of the final norm is the last layer's output. Only its result is saved.
    fn save_head(&self, key: &str, tensor: &Tensor) {
        let (name, _, predictors, _) = CASES[self.case];
        let row = tensor.reshape((1, ())).unwrap();
        save_tensor(
            self.root.join(format!("{name}.head.{key}")),
            &row,
            predictors * row.elem_count() * row.dtype().size_in_bytes(),
        );
    }

    /// Whether this was the last row of the last case.
    fn end_head(&mut self) -> bool {
        assert!(std::mem::take(&mut self.head));
        let total = CASES[self.case].1;
        if self.rows[TEXT_LAYERS - 1] == total {
            assert_eq!(self.rows, [total; TEXT_LAYERS]);
            self.rows = [0; TEXT_LAYERS];
            self.case += 1;
        }
        self.case == CASES.len()
    }

    /// The parts of this layer's chunk to save, as offset and length.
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
            .map(|(start, stop)| (start - first, stop - start))
            .collect()
    }

    fn save(&self, key: &str, tensor: &Tensor) {
        let (name, total, ..) = CASES[self.case];
        let layer = self.layer.unwrap();
        for (offset, len) in self.parts(key) {
            let rows = tensor.reshape((self.chunk, ())).unwrap();
            let part = rows.narrow(0, offset, len).unwrap();
            let width = part.dim(1).unwrap();
            save_tensor(
                self.root.join(format!("{name}.{layer}.{key}")),
                &part,
                total * width * part.dtype().size_in_bytes(),
            );
        }
    }
}

fn with(f: impl FnOnce(&mut Steps)) {
    if let Some(steps) = STEPS.lock().unwrap().as_mut() {
        if steps.layer.is_some() {
            f(steps);
        }
    }
}

pub(super) fn start(index: usize) {
    if let Some(steps) = STEPS.lock().unwrap().as_mut() {
        if steps.start(index) {
            w4a8_witness(Some(activation));
        }
    }
}

pub(super) fn end() {
    if let Some(steps) = STEPS.lock().unwrap().as_mut() {
        if spans(steps.case, steps.layer.unwrap()).is_some() {
            w4a8_witness(None);
        }
        if steps.end() {
            w4a8_witness(Some(activation));
        }
    }
}

pub(super) fn observe(rows: &[(&'static str, &Tensor)]) {
    with(|steps| {
        for (key, tensor) in rows {
            steps.save(key, tensor);
        }
    });
}

pub(super) fn weighted(x: &Tensor, y: &Tensor) {
    if let Some(steps) = STEPS.lock().unwrap().as_ref().filter(|steps| steps.head) {
        steps.save_head("norm", y);
        return;
    }
    with(|steps| {
        let (input, output) = [
            ("input", "norm"),
            ("o", "post_attn"),
            ("residual", "pre_ff"),
            ("down", "post_ff"),
        ][steps.weighted];
        if steps.weighted == 0 {
            steps.chunk = x.dim(1).unwrap();
        }
        steps.weighted += 1;
        steps.save(input, x);
        steps.save(output, y);
    });
}

pub(super) fn unscaled(x: &Tensor, y: &Tensor) {
    with(|steps| {
        let (input, output) = [("q", "q_norm"), ("k", "k_norm")][steps.unscaled];
        steps.unscaled += 1;
        steps.save(input, x);
        steps.save(output, y);
    });
}

/// The codes and scale that this projection multiplies, not a recomputation.
fn activation(module: &str, codes: &Tensor, scale: &Tensor) {
    if module == "lm_head" {
        let mut slot = STEPS.lock().unwrap();
        let steps = slot.as_mut().unwrap();
        steps.save_head("codes", &codes.to_dtype(DType::BF16).unwrap());
        steps.save_head("scale", scale);
        w4a8_witness(None);
        if steps.end_head() {
            *slot = None;
        }
        return;
    }
    with(|steps| {
        let prefix = format!("model.language_model.layers.{}.", steps.layer.unwrap());
        let key = match module.strip_prefix(&prefix).unwrap() {
            "self_attn.q_proj" => "q",
            "self_attn.k_proj" => "k",
            "self_attn.v_proj" => "v",
            "self_attn.gate_proj" => "gate",
            "self_attn.o_proj" => "o",
            "mlp.gate_proj" => "mlp_gate",
            "mlp.up_proj" => "up",
            "mlp.down_proj" => "down",
            other => panic!("unexpected W4A8 projection {other}"),
        };
        // Every code from -127 to 127 is exact in BF16.
        let codes = codes.to_dtype(DType::BF16).unwrap();
        steps.save(&format!("{key}.codes"), &codes);
        steps.save(&format!("{key}.scale"), scale);
    });
}

/// The packed global K and V bytes, in token-major order.
pub(super) fn pack(codes: &Tensor, metadata: &Tensor) {
    with(|steps| {
        for (key, tensor) in [("kv_codes", codes), ("kv_meta", metadata)] {
            steps.save(key, &tensor.transpose(1, 2).unwrap());
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    /// Every layer sees one forward of `rows` rows. Returns whether the head follows.
    fn forward(
        steps: &mut Steps,
        rows: usize,
        saved: &mut BTreeMap<(usize, usize), [usize; 2]>,
    ) -> bool {
        let mut head = false;
        for layer in 0..TEXT_LAYERS {
            assert_eq!(
                steps.start(layer),
                LAYERS.contains(&layer) || steps.case == 0
            );
            (steps.chunk, steps.weighted, steps.unscaled) = (rows, 4, 2);
            for (count, key) in saved
                .entry((steps.case, layer))
                .or_default()
                .iter_mut()
                .zip(["tap", "v"])
            {
                *count += steps.parts(key).iter().map(|(_, len)| len).sum::<usize>();
            }
            head = steps.end();
            assert!(!head || layer + 1 == TEXT_LAYERS);
        }
        head
    }

    #[test]
    fn every_layer_and_every_predictor_row_is_captured_once() {
        let mut steps = Steps::new(PathBuf::new());
        let mut saved = BTreeMap::new();
        for (case, (_, total, predictors, _)) in CASES.into_iter().enumerate() {
            assert_eq!(steps.case, case);
            // The first tile of a prompt reaches the head, but it is not a predictor row.
            assert!(!forward(&mut steps, total - predictors, &mut saved));
            for row in 1..=predictors {
                assert!(forward(&mut steps, 1, &mut saved));
                assert_eq!(
                    steps.end_head(),
                    row == predictors && case + 1 == CASES.len()
                );
            }
        }
        for ((case, layer), counts) in saved {
            let (_, total, _, spans) = CASES[case];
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
