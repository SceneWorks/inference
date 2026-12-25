//! W4A8 decoder operands for the own-input step check (SW-7687). The sealed
//! plan's policy enables it. It copies selected rows of the ordinary frozen
//! cases and changes no operand. See `quant_native.md`.
use super::{save_tensor, DType, Tensor, TEXT_LAYERS};
use candle_layers::glimmer_int4::w4a8_witness;
use std::{
    path::PathBuf,
    sync::{LazyLock, Mutex},
};

/// Local 0 and 49, global 3 and 51. Layer 49 is also a whole-model tap.
const LAYERS: [usize; 4] = [0, 3, 49, 51];
/// Frozen case order, decoder rows, and the row spans saved for every step.
type Case = (&'static str, usize, &'static [(usize, usize)]);
const CASES: [Case; 7] = [
    ("short", 161, &[(0, 32), (129, 161)]),
    ("window", 2367, &[(2032, 2064), (2335, 2367)]),
    (
        "long",
        17167,
        &[(8192, 8224), (16368, 16400), (17135, 17167)],
    ),
    ("image", 164, &[(132, 164)]),
    ("video", 181, &[(149, 181)]),
    ("tool", 729, &[(697, 729)]),
    ("schema", 215, &[(183, 215)]),
];

struct Steps {
    root: PathBuf,
    case: usize,
    rows: [usize; TEXT_LAYERS],
    layer: Option<usize>,
    chunk: usize,
    weighted: usize,
    unscaled: usize,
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
    Some(Steps {
        root,
        case: 0,
        rows: [0; TEXT_LAYERS],
        layer: None,
        chunk: 0,
        weighted: 0,
        unscaled: 0,
    })
}

impl Steps {
    fn save(&self, key: &str, tensor: &Tensor) {
        let Some(layer) = self.layer.filter(|layer| LAYERS.contains(layer)) else {
            return;
        };
        let (name, total, spans) = CASES[self.case];
        let first = self.rows[layer];
        let last = first + self.chunk;
        // Attention reads every earlier key and value.
        let history = [(0, total)];
        let spans: &[(usize, usize)] = match key {
            "k_rope" | "v" | "kv_codes" | "kv_meta" => &history,
            _ => spans,
        };
        let rows = tensor.reshape((self.chunk, ())).unwrap();
        for &(start, stop) in spans {
            let (start, stop) = (start.max(first), stop.min(last));
            if start < stop {
                let part = rows.narrow(0, start - first, stop - start).unwrap();
                let width = part.dim(1).unwrap();
                save_tensor(
                    self.root.join(format!("{name}.{layer}.{key}")),
                    &part,
                    total * width * part.dtype().size_in_bytes(),
                );
            }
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
        assert!(steps.layer.replace(index).is_none());
        (steps.chunk, steps.weighted, steps.unscaled) = (0, 0, 0);
        if LAYERS.contains(&index) {
            w4a8_witness(Some(activation));
        }
    }
}

pub(super) fn end() {
    let mut slot = STEPS.lock().unwrap();
    let Some(steps) = slot.as_mut() else { return };
    let layer = steps.layer.take().unwrap();
    assert_eq!((steps.weighted, steps.unscaled), (4, 2));
    if LAYERS.contains(&layer) {
        w4a8_witness(None);
    }
    steps.rows[layer] += steps.chunk;
    let total = CASES[steps.case].1;
    assert!(steps.rows[layer] <= total);
    if layer + 1 == TEXT_LAYERS && steps.rows[layer] == total {
        assert_eq!(steps.rows, [total; TEXT_LAYERS]);
        steps.rows = [0; TEXT_LAYERS];
        steps.case += 1;
        if steps.case == CASES.len() {
            *slot = None;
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
