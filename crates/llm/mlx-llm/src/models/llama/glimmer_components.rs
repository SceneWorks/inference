//! Manual MLX W4A8 and adapted BF16 diagnostics. Replay each operation on its actual
//! inputs, never on a previous replay value. Host FP32 reductions are a
//! diagnostic comparator, not the independent CUDA oracle or a release gate.
use crate::primitives::nn::{contiguous, to_f32_host};
use core_llm::glimmer::{self as g, HEAD_DIM as D, HIDDEN_SIZE as H, INTERMEDIATE_SIZE as I};
use half::{bf16, f16};
use mlx_layers::glimmer_int4::{observe_projections, Packed};
use mlx_rs::{ops::indexing::TryIndexOp, Array, Dtype};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{cell::RefCell, collections::BTreeMap};

pub(crate) mod steps;

pub(crate) const PROMPT: usize = 724;
const LAYER: usize = 37;
const Q: usize = g::NUM_HEADS * D;
const KV: usize = g::KV_HEADS * D;

#[derive(Default)]
struct Trace {
    image: bool,
    packed: bool,
    positions: usize,
    active: bool,
    projections: usize,
    norms: usize,
    rows: BTreeMap<&'static str, Vec<f32>>,
    metrics: BTreeMap<String, Value>,
}

thread_local! {
    static TRACE: RefCell<Option<Trace>> = const { RefCell::new(None) };
}

pub(crate) fn capture(forward: impl FnOnce()) -> (Value, Vec<u8>) {
    capture_at(false, true, forward)
}

pub(crate) fn capture_image(forward: impl FnOnce()) -> (Value, Vec<u8>) {
    capture_at(true, false, forward)
}

pub(crate) fn capture_packed_image(forward: impl FnOnce()) -> (Value, Vec<u8>) {
    capture_at(true, true, forward)
}

fn capture_at(image: bool, packed: bool, forward: impl FnOnce()) -> (Value, Vec<u8>) {
    let (case, layer, prompt) = if image {
        ("image", 25, 159)
    } else {
        ("tool", LAYER, PROMPT)
    };
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            observe_projections(None);
            TRACE.with(|slot| slot.take());
        }
    }
    TRACE.with(|slot| {
        assert!(slot
            .replace(Some(Trace {
                image,
                packed,
                ..Trace::default()
            }))
            .is_none())
    });
    let _reset = Reset;
    forward();
    let t = TRACE.with(|slot| slot.take().unwrap());
    assert!(!t.active);
    assert_eq!(
        (t.positions, t.projections, t.norms),
        (prompt + 5, if packed { 8 } else { 0 }, 4)
    );
    // Select the channel only after comparing the captured tap with the
    // independent predictor. Keep these four rows in guarded scratch.
    let adds = ["input", "post_attn", "residual", "post_ff"]
        .into_iter()
        .flat_map(|key| t.rows[key].iter().flat_map(|x| x.to_le_bytes()))
        .collect();
    (
        json!({"case":case,"position":prompt-1,"layer":layer,"kv_rows":prompt,
        "input_sha256":digest(&t.rows["input"]), "key_sha256":digest(&t.rows["keys"]),"value_sha256":digest(&t.rows["values"]),
        "metrics":t.metrics}),
        adds,
    )
}

fn active(f: impl FnOnce(&mut Trace)) {
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut().filter(|t| t.active) {
            f(t);
        }
    });
}

pub(super) fn enter(index: usize, x: &Array) {
    steps::start(index, x);
    if index == 0 && x.shape().get(1) == Some(&159) {
        TRACE.with_borrow(|slot| {
            if slot.as_ref().is_some_and(|t| t.image && t.packed) {
                observe_projections(Some(first_query));
            }
        });
    }
    if !matches!(index, LAYER | 25) {
        return;
    }
    TRACE.with(|slot| {
        if let Some(t) = slot.borrow_mut().as_mut() {
            if index != if t.image { 25 } else { LAYER } {
                return;
            }
            assert!(!t.active);
            t.positions += x.shape()[1] as usize;
            if t.positions == if t.image { 159 } else { PROMPT } {
                assert_eq!(x.shape()[0], 1);
                t.active = true;
                if t.packed {
                    observe_projections(Some(projection));
                }
            }
        }
    });
}

pub(super) fn exit(output: &Array) {
    steps::end(output);
    active(|t| {
        let y = last(output, H);
        t.check(
            "tap",
            &y,
            &combine(&t.rows["residual"], &t.rows["post_ff"], false),
        );
        observe_projections(None);
        t.active = false;
    });
}

fn bf(x: f32) -> f32 {
    bf16::from_f32(x).to_f32()
}

fn digest(x: &[f32]) -> String {
    let mut hash = Sha256::new();
    for v in x {
        hash.update(v.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

fn last(x: &Array, width: usize) -> Vec<f32> {
    let x = x.reshape(&[-1, width as i32]).unwrap();
    to_f32_host(&x.try_index(x.shape()[0] - 1).unwrap()).unwrap()
}

impl Trace {
    fn check(&mut self, key: &str, actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        let mut different = 0usize;
        let mut squared = 0.;
        let mut maximum = 0.;
        let mut channel = 0;
        for (i, (&a, &b)) in actual.iter().zip(expected).enumerate() {
            assert!(a.is_finite() && b.is_finite());
            let error = (f64::from(a) - f64::from(b)).abs();
            squared += error * error;
            different += usize::from(error != 0.);
            if error > maximum {
                channel = i;
                maximum = error;
            }
        }
        let stats = json!({"elements":actual.len(),"different":different,"channel":channel,
            "max_abs":maximum,"rmse":(squared / actual.len() as f64).sqrt(),
            "actual":f64::from(actual[channel]),"host":f64::from(expected[channel]),
            "actual_sha256":digest(actual),"host_sha256":digest(expected)});
        assert!(self.metrics.insert(key.into(), stats).is_none());
    }
}

fn rms(x: &[f32], width: usize, eps: f32, scale: Option<&[f32]>) -> Vec<f32> {
    let mut out = Vec::with_capacity(x.len());
    for row in x.chunks_exact(width) {
        let ms = row.iter().map(|v| v * v).sum::<f32>() / width as f32;
        let inv = (ms + eps).sqrt().recip();
        out.extend(
            row.iter()
                .enumerate()
                .map(|(i, v)| bf(v * inv * scale.map_or(1., |s| s[i]))),
        );
    }
    out
}

fn combine(a: &[f32], b: &[f32], product: bool) -> Vec<f32> {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b)
        .map(|(x, y)| bf(if product { x * y } else { x + y }))
        .collect()
}

/// The packed global attention, which returns before the ordinary attention is observed.
pub(super) fn packed_attention(
    [q, k, v, out]: [&Array; 4],
    cache: impl FnOnce() -> crate::Result<Option<(Array, Array)>>,
) {
    steps::attention(q, k, v, out);
    steps::pack(cache);
}

pub(super) fn norm(input: &Array, weight: &Array, eps: f32, out: &Array) {
    steps::weighted(input, out);
    active(|t| {
        let (before, after) = [
            ("input", "norm"),
            ("o", "post_attn"),
            ("residual", "pre_ff"),
            ("down", "post_ff"),
        ][t.norms];
        let expected_eps = if t.norms.is_multiple_of(2) {
            g::RMS_NORM_EPS
        } else {
            g::POST_NORM_EPS
        };
        assert_eq!(eps, expected_eps as f32);
        t.norms += 1;
        let x = last(input, H);
        if before == "residual" {
            t.check(
                before,
                &x,
                &combine(&t.rows["input"], &t.rows["post_attn"], false),
            );
        } else if t.packed && matches!(before, "o" | "down") {
            assert_eq!(x, t.rows[before]);
        }
        let scale = to_f32_host(weight).unwrap();
        assert_eq!(scale.len(), H);
        let y = last(out, H);
        t.check(after, &y, &rms(&x, H, eps, Some(&scale)));
        t.rows.insert(before, x);
        t.rows.insert(after, y);
    });
}

pub(super) fn heads(key: &'static str, x: &Array) {
    steps::heads(key, x);
    active(|t| {
        let (name, width) = if key == "q_norm" { ("q", Q) } else { ("k", KV) };
        let y = last(x, width);
        if t.packed {
            let expected = rms(&t.rows[name], D, g::RMS_NORM_EPS as f32, None);
            t.check(key, &y, &expected);
        }
        t.rows.insert(key, y);
    });
}

fn rotate(x: &[f32], prompt: usize) -> Vec<f32> {
    let mut out = vec![0.; x.len()];
    for (input, output) in x.chunks_exact(D).zip(out.chunks_exact_mut(D)) {
        for j in 0..D / 2 {
            let inv = (g::ROPE_THETA as f32)
                .powf((2 * j) as f32 / D as f32)
                .recip();
            let (s, c) = (inv * (prompt - 1) as f32).sin_cos();
            let (a, b) = (input[j], input[j + D / 2]);
            output[j] = bf(a * c - b * s);
            output[j + D / 2] = bf(b * c + a * s);
        }
    }
    out
}

// Single final causal query, grouped heads. No other positions or requests.
fn attend(q: &[f32], keys: &[f32], values: &[f32], prompt: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(Q);
    for (head, query) in q.chunks_exact(D).enumerate() {
        let start = (head / (g::NUM_HEADS / g::KV_HEADS)) * prompt * D;
        let range = start..start + prompt * D;
        let mut scores: Vec<_> = keys[range.clone()]
            .chunks_exact(D)
            .map(|k| {
                k.iter().zip(query).map(|(k, q)| k * q).sum::<f32>() * (D as f32).sqrt().recip()
            })
            .collect();
        let max = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        scores.iter_mut().for_each(|v| *v = (*v - max).exp());
        let total = scores.iter().sum::<f32>();
        let mut row = [0f32; D];
        for (score, v) in scores.iter().zip(values[range].chunks_exact(D)) {
            let p = score / total;
            for (x, y) in row.iter_mut().zip(v) {
                *x += p * y;
            }
        }
        out.extend(row.map(bf));
    }
    out
}

pub(super) fn attention(q: &Array, k: &Array, v: &Array, out: &Array) {
    steps::attention(q, k, v, out);
    active(|t| {
        let prompt = t.positions;
        let shape = [1, g::KV_HEADS as i32, prompt as i32, D as i32];
        assert_eq!(k.shape(), shape);
        assert_eq!(v.shape(), shape);
        let token = |a: &Array| {
            let token = a.shape()[2] - 1;
            to_f32_host(&a.try_index((0, .., token, ..)).unwrap()).unwrap()
        };
        let query = token(q);
        let scaled: Vec<_> = t.rows["q_norm"]
            .iter()
            .map(|v| bf(v * g::QK_SCALE_FACTOR as f32))
            .collect();
        t.check("q_rope", &query, &rotate(&scaled, prompt));
        t.check("k_rope", &token(k), &rotate(&t.rows["k_norm"], prompt));
        if t.packed {
            assert_eq!(token(v), t.rows["v"]);
        }
        let (keys, values) = (to_f32_host(k).unwrap(), to_f32_host(v).unwrap());
        let result = token(out);
        t.check(
            "attention",
            &result,
            &attend(&query, &keys, &values, prompt),
        );
        t.rows.insert("attention", result);
        t.rows.insert("keys", keys);
        t.rows.insert("values", values);
    });
}

// Independently unpack the exact stored fractional Q4 operands. Read one
// contiguous packed matrix at a time and never expand it into dense storage.
fn dot(weight: &Packed, codes: &[f32], scale: f32) -> Vec<f32> {
    let [n, k] = weight.shape().map(|v| v as usize);
    assert_eq!(codes.len(), k);
    assert_eq!(weight.format_id(), "glimmer-int4-w4a8");
    let operands = weight.operands();
    let array =
        |key| contiguous(operands.iter().find(|(name, _)| *name == key).unwrap().1).unwrap();
    let (packed, scales, offsets) = (
        array("weight_packed"),
        array("weight_scale"),
        array("weight_offset"),
    );
    let data = packed.as_slice::<u8>();
    let scales = scales.as_slice::<f16>();
    let offsets = offsets.as_slice::<f16>();
    let mut result = Vec::with_capacity(n);
    let group = g::int4::Format::FractionalQ4.group();
    for (i, row) in data.chunks_exact(k / 2).enumerate() {
        let mut sum = 0f32;
        for (j, pair) in row.iter().enumerate() {
            let index = (i * k + 2 * j) / group;
            let (s, b) = (scales[index].to_f32(), offsets[index].to_f32());
            sum += codes[2 * j] * bf((f32::from(pair & 15) + b) * s);
            sum += codes[2 * j + 1] * bf((f32::from(pair >> 4) + b) * s);
        }
        result.push(bf(sum * scale));
    }
    result
}

fn check_activation(t: &mut Trace, name: &str, input: &[f32], actual: &[f32], signed: &[f32]) {
    let amax = input.iter().map(|v| v.abs()).fold(0., f32::max);
    let scale = f16::from_f32((amax / 127.).max(g::int4::MIN_SCALE)).to_f32();
    t.check(&format!("{name}.scale"), actual, &[scale]);
    let quantized: Vec<_> = input
        .iter()
        .map(|v| (v / actual[0]).round_ties_even().clamp(-127., 127.))
        .collect();
    t.check(&format!("{name}.codes"), signed, &quantized);
}

// Layer zero's query projection is the first dynamic quantization after
// splicing. Token 158 is an unchanged text control before attention mixes rows.
fn first_query(weight: &Packed, x: &Array, quantized: Option<[&Array; 2]>, _: &Array) {
    let [codes, s] = quantized.unwrap();
    observe_projections(None);
    assert_eq!(weight.shape(), [Q as i32, H as i32]);
    assert_eq!(x.dtype(), Dtype::Bfloat16);
    TRACE.with_borrow_mut(|slot| {
        let t = slot.as_mut().unwrap();
        assert!(t.image && t.packed && t.positions == 0);
        for pos in [150_i32, 151, 158] {
            let row = |a: &Array| {
                let data = a.reshape(&[159, -1]).unwrap();
                to_f32_host(&data.try_index(pos).unwrap()).unwrap()
            };
            check_activation(t, &format!("layer0.{pos}.q"), &row(x), &row(s), &row(codes));
        }
    });
}

fn projection(weight: &Packed, x: &Array, quantized: Option<[&Array; 2]>, y: &Array) {
    let [codes, s] = quantized.unwrap();
    active(|t| {
        let (name, k, n) = [
            ("q", H, Q),
            ("k", H, KV),
            ("v", H, KV),
            ("gate", H, Q),
            ("o", Q, H),
            ("mlp_gate", H, I),
            ("up", H, I),
            ("down", I, H),
        ][t.projections];
        t.projections += 1;
        assert_eq!(weight.shape(), [n as i32, k as i32]);
        assert_eq!(x.dtype(), Dtype::Bfloat16);
        let input = last(x, k);
        if matches!(name, "o" | "down") {
            let (label, gate, other) = if name == "o" {
                ("o_in", "gate", "attention")
            } else {
                ("down_in", "mlp_gate", "up")
            };
            let activated: Vec<_> = t.rows[gate]
                .iter()
                .map(|v| {
                    let numerator = if name == "o" { 1. } else { *v };
                    bf(numerator / (1. + (-v).exp()))
                })
                .collect();
            t.check(label, &input, &combine(&activated, &t.rows[other], true));
        } else {
            let key = if matches!(name, "mlp_gate" | "up") {
                "pre_ff"
            } else {
                "norm"
            };
            assert_eq!(input, t.rows[key]);
        }
        let actual = last(s, 1);
        let signed = last(codes, k);
        check_activation(t, name, &input, &actual, &signed);
        let output = last(y, n);
        t.check(name, &output, &dot(weight, &signed, actual[0]));
        t.rows.insert(name, output);
    });
}
