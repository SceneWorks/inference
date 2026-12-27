//! Decoder operands for three own-input step checks (SW-7687). They copy selected rows of the
//! ordinary frozen cases and change no operand. The policy of the sealed plan enables the W4A8
//! check, see `quant_native.md`. [`capture_lora`] runs those of LoRA: on NVFP4, see
//! `nvfp4_lora_layers_v1.md`, and on BF16 and W4A16, see `lora_layers_v1.md`.
#[cfg(feature = "cuda")]
use super::{save_bytes, TEXT_WIDTH};
use super::{save_tensor, DType, Tensor, TEXT_LAYERS};
use candle_layers::glimmer_int4::w4a8_witness;
use core_llm::adapter::glimmer::Projection;
use std::{
    collections::BTreeMap,
    path::{Path, PathBuf},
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

#[derive(Clone, Copy, PartialEq)]
enum Check {
    W4a8,
    /// LoRA with the published fixture, or with the adapter that has all 416 targets. Only NVFP4
    /// has W4A4 products.
    Lora {
        full: bool,
        w4a4: bool,
    },
}

impl Check {
    fn cases(self) -> &'static [Case] {
        match self {
            Self::Lora { full: true, .. } => &CASES[..1],
            _ => &CASES,
        }
    }

    /// The rows saved for this layer of this case.
    fn spans(self, case: usize, layer: usize) -> Option<&'static [(usize, usize)]> {
        if !matches!(self, Self::Lora { full: true, .. }) && LAYERS.contains(&layer) {
            Some(CASES[case].3)
        } else {
            (case == 0).then_some(EVERY_LAYER)
        }
    }

    fn w4a4(self) -> bool {
        matches!(self, Self::Lora { w4a4: true, .. })
    }

    /// Start or stop observing the activation codes that the kernels multiply.
    fn observe_codes(self, on: bool) {
        if self == Self::W4a8 {
            w4a8_witness(on.then_some(activation));
        } else if self.w4a4() {
            #[cfg(feature = "cuda")]
            candle_quant_kernels::cublaslt::modelopt_static_witness(on.then_some(packed));
        }
    }
}

/// How production computed the rows of one forward. Every layer of it agrees. Global layers over a
/// packed cache have their own attention.
#[derive(Default)]
struct Forward {
    first: usize,
    rows: usize,
    products: Option<&'static str>,
    attention: Option<&'static str>,
    packed_attention: Option<&'static str>,
}

struct Steps {
    check: Check,
    root: PathBuf,
    case: usize,
    rows: [usize; TEXT_LAYERS],
    layer: Option<usize>,
    chunk: usize,
    weighted: usize,
    unscaled: usize,
    /// The decoder has just finished a predictor row, so its final norm and head follow.
    head: bool,
    /// W4A4 products of the current layer, and the two factors that each one used.
    packed: usize,
    #[cfg(feature = "cuda")]
    globals: BTreeMap<(usize, usize, usize), [u32; 2]>,
    paths: Vec<Vec<Forward>>,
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
    Some(Steps::new(Check::W4a8, root))
}

impl Steps {
    fn new(check: Check, root: PathBuf) -> Self {
        Self {
            check,
            root,
            case: 0,
            rows: [0; TEXT_LAYERS],
            layer: None,
            chunk: 0,
            weighted: 0,
            unscaled: 0,
            head: false,
            packed: 0,
            #[cfg(feature = "cuda")]
            globals: BTreeMap::new(),
            paths: Vec::new(),
        }
    }

    /// Whether the projections of this layer are observed.
    fn start(&mut self, index: usize) -> bool {
        assert!(!self.head && self.layer.replace(index).is_none());
        (self.chunk, self.weighted, self.unscaled, self.packed) = (0, 0, 0, 0);
        self.spans(index).is_some()
    }

    fn spans(&self, layer: usize) -> Option<&'static [(usize, usize)]> {
        self.check.spans(self.case, layer)
    }

    /// Whether the output head is observed next.
    fn end(&mut self) -> bool {
        let layer = self.layer.take().unwrap();
        assert_eq!((self.weighted, self.unscaled), (4, 2));
        self.rows[layer] += self.chunk;
        let (_, total, predictors, _) = CASES[self.case];
        assert!(self.rows[layer] <= total);
        let packed = self.check.w4a4() && self.spans(layer).is_some();
        assert_eq!(self.packed, if packed { 3 } else { 0 });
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
        self.case == self.check.cases().len()
    }

    /// Note how production computes the current forward.
    fn path(
        &mut self,
        choose: impl FnOnce(&mut Forward) -> &mut Option<&'static str>,
        name: &'static str,
    ) {
        let (first, rows) = (self.rows[self.layer.unwrap()], self.chunk);
        self.paths
            .resize_with(self.paths.len().max(self.case + 1), Vec::new);
        let forwards = &mut self.paths[self.case];
        if forwards.last().is_none_or(|path| path.first != first) {
            forwards.push(Forward {
                first,
                rows,
                ..Default::default()
            });
        }
        let path = forwards.last_mut().unwrap();
        assert_eq!(path.rows, rows);
        assert_eq!(*choose(path).get_or_insert(name), name);
    }

    /// The parts of this layer's chunk to save, as offset and length.
    fn parts(&self, key: &str) -> Vec<(usize, usize)> {
        let layer = self.layer.unwrap();
        let first = self.rows[layer];
        let last = first + self.chunk;
        // Attention reads every earlier key and value.
        let history = [(0, CASES[self.case].1)];
        let spans = match (self.spans(layer), key) {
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

    /// One W4A4 activation as its kernel packed it: two codes per byte and one scale per block.
    #[cfg(feature = "cuda")]
    fn save_packed(&mut self, sizes: [usize; 3], globals: [u32; 2], codes: &[u8], scales: &[u8]) {
        let (name, total, ..) = CASES[self.case];
        let layer = self.layer.unwrap();
        let [rows, inputs, outputs] = sizes;
        const HIDDEN: usize = TEXT_WIDTH;
        let (key, shape) = [
            ("mlp_gate", [HIDDEN, super::MLP_WIDTH]),
            ("up", [HIDDEN, super::MLP_WIDTH]),
            ("down", [super::MLP_WIDTH, HIDDEN]),
        ][self.packed];
        assert_eq!((rows, [inputs, outputs]), (self.chunk, shape));
        assert_eq!(
            (codes.len(), scales.len()),
            (rows * inputs / 2, rows * inputs / 16)
        );
        let first = !self.globals.contains_key(&(self.case, layer, self.packed));
        let seen = self
            .globals
            .entry((self.case, layer, self.packed))
            .or_insert(globals);
        assert_eq!(*seen, globals, "{name} {layer} {key}");
        self.packed += 1;
        let path = |kind: &str| self.root.join(format!("{name}.{layer}.{key}.{kind}"));
        if first {
            save_bytes(path("globals"), &globals.map(u32::to_le_bytes).concat(), 8);
        }
        for (offset, len) in self.parts(key) {
            for (kind, bytes) in [("codes", codes), ("scales", scales)] {
                let width = bytes.len() / rows;
                let part = &bytes[offset * width..(offset + len) * width];
                save_bytes(path(kind), part, total * width);
            }
        }
    }

    fn finish(self) -> serde_json::Value {
        let cases = self.check.cases();
        assert!(self.layer.is_none() && !self.head);
        assert_eq!((self.case, self.paths.len()), (cases.len(), cases.len()));
        let forwards = |paths: Vec<Forward>| -> Vec<_> {
            paths
                .into_iter()
                .map(|path| {
                    let mut row = serde_json::json!({"first": path.first, "rows": path.rows,
                        "products": path.products.unwrap(), "attention": path.attention.unwrap()});
                    if let Some(packed) = path.packed_attention {
                        row["packed_attention"] = packed.into();
                    }
                    row
                })
                .collect()
        };
        cases
            .iter()
            .zip(self.paths)
            .map(|(case, paths)| (case.0.to_owned(), forwards(paths).into()))
            .collect::<serde_json::Map<_, _>>()
            .into()
    }
}

/// Run every case of this adapter once and save its operands. Returns the product and attention
/// path of each forward.
pub(crate) fn capture_lora(
    root: &Path,
    full: bool,
    w4a4: bool,
    forward: impl FnOnce(),
) -> serde_json::Value {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            // A panic inside a hook poisons the lock, and that panic is the failure to report.
            if let Ok(mut slot) = STEPS.lock() {
                slot.take();
            }
        }
    }
    let steps = Steps::new(Check::Lora { full, w4a4 }, root.to_owned());
    assert!(STEPS.lock().unwrap().replace(steps).is_none());
    let _reset = Reset;
    forward();
    let steps = STEPS.lock().unwrap().take().unwrap();
    steps.finish()
}

/// Whether the current layer saves the planes of its adapted projections.
pub(crate) fn wants_adapter() -> bool {
    STEPS.lock().unwrap().as_ref().is_some_and(|steps| {
        steps.check != Check::W4a8
            && steps
                .layer
                .is_some_and(|layer| steps.spans(layer).is_some())
    })
}

/// The base product, `A x`, the residual and the output of one adapted projection.
pub(crate) fn adapted(
    (layer, target): (usize, Projection),
    products: &'static str,
    [base, h, residual, adapted]: [&Tensor; 4],
) {
    with(|steps| {
        assert_eq!(steps.layer, Some(layer));
        steps.path(|path| &mut path.products, products);
        let key = match target {
            Projection::SelfAttnQProj => "q",
            Projection::SelfAttnKProj => "k",
            Projection::SelfAttnVProj => "v",
            Projection::SelfAttnGateProj => "gate",
            Projection::SelfAttnOProj => "o",
            Projection::MlpGateProj => "mlp_gate",
            Projection::MlpUpProj => "up",
            Projection::MlpDownProj => "down",
        };
        for (plane, tensor, dtype) in [
            ("base", base, DType::BF16),
            ("h", h, DType::F32),
            ("residual", residual, DType::F32),
            ("adapted", adapted, DType::BF16),
        ] {
            assert_eq!(tensor.dtype(), dtype, "{layer} {key} {plane}");
            steps.save(&format!("{key}.{plane}"), tensor);
        }
    });
}

/// Which attention kernel serves the current layer.
pub(crate) fn attended(name: &'static str) {
    with(|steps| {
        if steps.check != Check::W4a8 {
            steps.path(|path| &mut path.attention, name);
        }
    });
}

/// Which attention kernel serves the current global layer over its packed cache.
pub(crate) fn attended_packed(name: &'static str) {
    with(|steps| {
        if steps.check != Check::W4a8 {
            steps.path(|path| &mut path.packed_attention, name);
        }
    });
}

#[cfg(feature = "cuda")]
fn packed(
    rows: usize,
    inputs: usize,
    outputs: usize,
    input: f32,
    weight: f32,
    codes: &[u8],
    scales: &[u8],
) -> candle_core::Result<()> {
    with(|steps| {
        let globals = [weight.to_bits(), input.to_bits()];
        steps.save_packed([rows, inputs, outputs], globals, codes, scales);
    });
    Ok(())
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
            steps.check.observe_codes(true);
        }
    }
}

pub(super) fn end() {
    if let Some(steps) = STEPS.lock().unwrap().as_mut() {
        if steps.spans(steps.layer.unwrap()).is_some() {
            steps.check.observe_codes(false);
        }
        // Only the W4A8 head has codes. The others multiply the BF16 norm itself.
        if steps.end() && steps.check == Check::W4a8 {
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
    if let Some(steps) = STEPS.lock().unwrap().as_mut().filter(|steps| steps.head) {
        steps.save_head("norm", y);
        if steps.check != Check::W4a8 {
            steps.end_head();
        }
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

    /// Every layer sees one forward of `rows` rows. Returns whether the head follows.
    fn forward(
        steps: &mut Steps,
        rows: usize,
        saved: &mut BTreeMap<(usize, usize), [usize; 2]>,
    ) -> bool {
        let mut head = false;
        for layer in 0..TEXT_LAYERS {
            let selected = steps.start(layer);
            let full = matches!(steps.check, Check::Lora { full: true, .. });
            assert_eq!(
                selected,
                LAYERS.contains(&layer) && !full || steps.case == 0
            );
            (steps.chunk, steps.weighted, steps.unscaled) = (rows, 4, 2);
            if selected && steps.check.w4a4() {
                steps.packed = 3;
            }
            steps.path(|path| &mut path.products, "ordinary");
            if layer % 4 == 3 && !steps.check.w4a4() {
                steps.path(|path| &mut path.packed_attention, "tiled");
            } else {
                steps.path(|path| &mut path.attention, "dense");
            }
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
        capture_once(Check::W4a8);
        for full in [false, true] {
            for w4a4 in [false, true] {
                capture_once(Check::Lora { full, w4a4 });
            }
        }
    }

    fn capture_once(check: Check) {
        let mut steps = Steps::new(check, PathBuf::new());
        let mut saved = BTreeMap::new();
        let cases = check.cases();
        for (case, &(_, total, predictors, _)) in cases.iter().enumerate() {
            assert_eq!(steps.case, case);
            // The first tile of a prompt reaches the head, but it is not a predictor row.
            assert!(!forward(&mut steps, total - predictors, &mut saved));
            for row in 1..=predictors {
                assert!(forward(&mut steps, 1, &mut saved));
                assert_eq!(
                    steps.end_head(),
                    row == predictors && case + 1 == cases.len()
                );
            }
        }
        for ((case, layer), counts) in saved {
            let (_, total, _, spans) = CASES[case];
            let rows = |spans: &[(usize, usize)]| spans.iter().map(|(a, b)| b - a).sum();
            let several =
                LAYERS.contains(&layer) && !matches!(check, Check::Lora { full: true, .. });
            let expected = match (several, case) {
                (true, _) => [rows(spans), total],
                (false, 0) => [rows(EVERY_LAYER), total],
                (false, _) => [0, 0],
            };
            assert_eq!(counts, expected, "case {case} layer {layer}");
        }
        let paths = steps.finish();
        assert_eq!(paths.as_object().unwrap().len(), cases.len());
        let short = paths["short"].as_array().unwrap();
        assert_eq!(short.len(), 1 + 6);
        let mut expected =
            serde_json::json!({"first":155,"rows":1,"products":"ordinary","attention":"dense"});
        if !check.w4a4() {
            expected["packed_attention"] = "tiled".into();
        }
        assert_eq!(short[1], expected);
    }

    /// The recorded path holds for all 52 layers, and each saved layer shows its three W4A4 products.
    #[test]
    fn a_layer_on_another_path_or_without_its_packed_products_stops_the_capture() {
        for (w4a4, second, packed, stops) in [
            (true, "stored", 3, false),
            (true, "dense", 3, true),
            (true, "stored", 2, true),
            (false, "stored", 0, false),
            (false, "stored", 3, true),
        ] {
            let check = Check::Lora { full: true, w4a4 };
            assert_eq!(check.cases().len(), 1);
            let outcome = std::panic::catch_unwind(|| {
                let mut steps = Steps::new(check, PathBuf::new());
                for attention in ["stored", second] {
                    steps.start(steps.rows.iter().filter(|rows| **rows > 0).count());
                    (steps.chunk, steps.weighted, steps.unscaled) = (1, 4, 2);
                    steps.packed = packed;
                    steps.path(|path| &mut path.attention, attention);
                    steps.end();
                }
            });
            assert_eq!(outcome.is_err(), stops, "{w4a4} {second} {packed}");
        }
    }
}
