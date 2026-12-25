//! Compares every product of the BF16 draft with its exact value, on the real weights and on the
//! inputs that the frozen cases give it, and samples what MLX holds over a long reply. It accepts
//! nothing.
use super::super::record::exact as record;
use super::*;
use crate::decode::{LogitsScope, SpeculativeTarget, TappedCausalLm};
use crate::primitives::nn::input_ids;
use crate::primitives::projection::Projection;
use mlx_layers::exec_policy::materialize_all;
use mlx_rs::ops::matmul;
use record::{Line, CASES, FOOTPRINT};

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-exact-cv-v1";

/// Rows of one product that are compared, beside the three that the reference keeps.
const ROWS: i32 = 16;
/// A short prompt and the reply after it.
const PROMPT: usize = 20;
const NEW: u32 = 2048;

/// One product: its weight, the compared rows of its input and output, and how many rows ran.
struct Product {
    weight: Array,
    x: Array,
    y: Array,
    rows: Vec<i32>,
    ran: i32,
}
thread_local! {static PRODUCTS:RefCell<Option<Vec<Product>>>=const{RefCell::new(None)};}

/// The first, middle and last row, which the reference keeps, and others in between.
fn compared(n: i32) -> Vec<i32> {
    let mut rows: Vec<_> = (0..ROWS).map(|i| i * (n - 1) / (ROWS - 1)).collect();
    rows.extend(kept(n));
    rows.sort_unstable();
    rows.dedup();
    rows
}

fn kept(n: i32) -> [i32; 3] {
    [0, (n - 1) / 2, n - 1]
}

pub(crate) fn product(p: &Projection, x: &Array, y: &Array) {
    PRODUCTS.with_borrow_mut(|products| {
        let Some(products) = products else { return };
        let Projection::Dense { weight, bias: None } = p else {
            panic!("expected a dense draft product")
        };
        assert!([weight, x, y].iter().all(|a| a.dtype() == Dtype::Bfloat16));
        let ran = x.shape()[1];
        let rows = compared(ran);
        let at = Array::from_slice(&rows, &[rows.len() as i32]);
        let pick = |a: &Array| {
            let flat = a.reshape(&[ran, -1]).unwrap();
            flat.take_axis(&at, 0).unwrap()
        };
        products.push(Product {
            weight: weight.clone(),
            x: pick(x),
            y: pick(y),
            rows,
            ran,
        });
    });
}

/// `x · weightᵀ` in `dtype` on the CPU. BF16 factors make every term exact in FP64.
fn cpu_product(x: &Array, weight: &Array, dtype: Dtype) -> Array {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let weight = weight.as_dtype(dtype).unwrap().t();
        let y = matmul(x.as_dtype(dtype).unwrap(), &weight).unwrap();
        let y = crate::primitives::nn::contiguous(&y).unwrap();
        materialize_all([&y]).unwrap();
        y
    })
}

fn exact(x: &Array, weight: &Array) -> Vec<f64> {
    cpu_product(x, weight, Dtype::Float64)
        .as_slice::<f64>()
        .to_vec()
}

fn once(exact: &[f64]) -> Vec<f32> {
    let round = |&v: &f64| half::bf16::from_f64(v).to_f32();
    exact.iter().map(round).collect()
}

/// How far `got` is from `exact`, against the error of rounding `exact` once.
fn line(got: &[f32], exact: &[f64]) -> Line {
    assert_eq!(got.len(), exact.len());
    let mut line = Line::default();
    for (&got, (&exact, once)) in got.iter().zip(exact.iter().zip(once(exact))) {
        let error = f64::from(got) - exact;
        line.other += u64::from(got != once);
        line.squares += error * error;
        line.sum += error;
    }
    line
}

/// `name`'s product against its exact value: as MLX computed it, as one FP32 sum with one rounding,
/// and as the exact value rounded once.
fn compare(case: &str, name: &str, p: &Product, reference: Option<(Array, Vec<f32>)>) -> Value {
    let want = exact(&p.x, &p.weight);
    let y = to_f32_host(&p.y).unwrap();
    let fp32: Vec<f32> = cpu_product(&p.x, &p.weight, Dtype::Float32)
        .as_slice::<f32>()
        .iter()
        .map(|&v| half::bf16::from_f32(v).to_f32())
        .collect();
    let mut lines = vec![
        ("mlx", line(&y, &want)),
        ("fp32", line(&fp32, &want)),
        ("once", line(&once(&want), &want)),
    ];
    if let Some((x, got)) = reference {
        // The same rows of MLX beside the reference's, each against its own input's exact value.
        let width = y.len() / p.rows.len();
        let (mut ours, mut ours_exact) = (Vec::new(), Vec::new());
        for row in kept(p.ran) {
            let i = p.rows.iter().position(|&r| r == row).unwrap() * width;
            ours.extend_from_slice(&y[i..i + width]);
            ours_exact.extend_from_slice(&want[i..i + width]);
        }
        let theirs = exact(&x, &p.weight);
        lines.extend([
            ("mlx_kept", line(&ours, &ours_exact)),
            ("reference_kept", line(&got, &theirs)),
            ("once_kept", line(&once(&theirs), &theirs)),
        ]);
    }
    record::product(
        (case, name),
        [p.ran as usize, p.rows.len(), y.len()],
        &lines,
    )
}

/// A plane that the reference stored, `[rows, width]`.
fn plane(proof: &NativeProof, case: &str, name: &str, rows: usize) -> Vec<f32> {
    let root = proof.draft_reference_path.as_ref().unwrap();
    let bytes = std::fs::read(root.join(format!("{case}.{name}.f32le"))).unwrap();
    assert!(bytes.len().is_multiple_of(4 * rows) && !bytes.is_empty());
    let value = |b: &[u8]| f32::from_le_bytes(b.try_into().unwrap());
    bytes.chunks_exact(4).map(value).collect()
}

fn products(proof: &NativeProof, model: &CausalLm, block: &BlockDraft) -> Vec<Value> {
    let BlockDraft::DFlash2(draft) = block else {
        panic!("expected DFlash2")
    };
    let mut out = Vec::new();
    let input = DraftInput::new(proof.second_input);
    for (case, end, len, anchor) in input.cases {
        assert!(CASES.contains(&case));
        PRODUCTS.set(Some(Vec::new()));
        let taps = super::super::body::taps(&input, block, end);
        let mut ctx = block.new_context(super::super::body::start(end) as i32);
        block.append_context(&mut ctx, &taps).unwrap();
        materialize_all(ctx.arrays()).unwrap();
        let mut tokens = vec![201818; len];
        tokens[0] = anchor;
        let embeds = model.embed_raw(&input_ids(&tokens)).unwrap();
        materialize_all([&draft.block(&ctx, &embeds).unwrap()]).unwrap();
        let products = PRODUCTS.take().unwrap();
        let names = record::names();
        assert_eq!(products.len(), names.len());
        drop((ctx, taps));
        for (name, p) in names.iter().zip(products) {
            materialize_all([&p.x, &p.y]).unwrap();
            let reference = match name.split_once("_context_v") {
                _ if name == "fc" => Some((
                    p.x.take_axis(
                        Array::from_slice(
                            &kept(p.ran)
                                .map(|r| p.rows.iter().position(|&q| q == r).unwrap() as i32),
                            &[3],
                        ),
                        0,
                    )
                    .unwrap(),
                    plane(proof, case, "context_fc", 3),
                )),
                Some(_) => {
                    let x = plane(proof, case, "context_norm", 3);
                    let x = Array::from_slice(&x, &[3, g::HIDDEN_SIZE as i32]);
                    Some((x, plane(proof, case, name, 3)))
                }
                None => None,
            };
            let row = compare(case, name, &p, reference);
            crate::provider::glimmer_proof::record::speed::publish("product", &row);
            out.push(row);
            drop(p);
            mlx_rs::memory::clear_cache();
        }
    }
    out
}

/// A reply of [`NEW`] tokens after a short prompt: what MLX and the process hold just before each
/// periodic release, with the check between steps and without it.
fn footprint(provider: &LlamaProvider, target: &TappedCausalLm<'_>, ids: &[i32]) -> Vec<Value> {
    use crate::decode::step_memory::{released, StepMemory};
    FOOTPRINT
        .iter()
        .map(|&(name, checked)| {
            let total = (ids.len(), NEW);
            let guard = checked.then(|| {
                let route = SpeculativeRoute::Plain;
                provider.step_memory([total], route).unwrap().unwrap()
            });
            let (mut cache, hidden, mut next) = super::speed::prefill(target, ids);
            drop(hidden);
            glimmer::end_prefill(&[]).unwrap();
            let bytes = || mlx_rs::memory::get_active_memory() + mlx_rs::memory::get_cache_memory();
            let process = crate::primitives::weights::process_footprint_bytes;
            let (before, start) = (released(), [bytes() as u64, process()]);
            let mut release = crate::decode::BufferRelease::new();
            release.count(1);
            let mut samples = Vec::new();
            let limit = StepMemory::limit();
            for step in 1..=NEW {
                let (x, position) = (input_ids(&[next]), cache.offset());
                let y = target
                    .forward(&mut cache, &x, position, LogitsScope::Last, true)
                    .unwrap();
                next = crate::primitives::sampler::argmax_rows_device(&y.logits).unwrap()[0];
                drop(y);
                if release.count(1) || step == NEW {
                    samples.push([u64::from(step), bytes() as u64, process()]);
                    mlx_rs::memory::clear_cache();
                }
            }
            let releases = released().0 - before.0;
            drop((guard, cache));
            mlx_rs::memory::clear_cache();
            let row = record::footprint(name, start, limit, releases, &samples);
            crate::provider::glimmer_proof::record::speed::publish("footprint", &row);
            row
        })
        .collect()
}

pub(in super::super) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    assert!(model.decodes_by_row() && provider.adapter_identity().is_none());
    let draft = &provider.block_draft.as_ref().unwrap().model;
    let products = products(proof, model, draft);
    mlx_rs::memory::clear_cache();
    let target = TappedCausalLm::for_draft(model, draft);
    let short = proof.reference.case("short").unwrap();
    let ids: Vec<i32> = short.input_ids[..PROMPT]
        .iter()
        .map(|&id| id as i32)
        .collect();
    record::generation(products, footprint(provider, &target, &ids))
}

/// Small whole numbers: every sum is exact in FP32, and only the last rounding can differ.
#[test]
fn a_product_is_compared_with_its_exact_value() {
    mlx_rs::with_new_default_stream(mlx_rs::Stream::cpu(), || {
        let bf16 = |v: &[f32], shape: &[i32]| {
            let a = Array::from_slice(v, shape);
            a.as_dtype(Dtype::Bfloat16).unwrap()
        };
        // 128 + 1 + 1/2 lies between two BF16 numbers, and 3 is one.
        let p = Product {
            weight: bf16(&[128., 1., 0.5, 1., 1., 1.], &[2, 3]),
            x: bf16(&[1., 1., 1.], &[1, 3]),
            y: bf16(&[130., 4.], &[1, 2]),
            rows: vec![0],
            ran: 1,
        };
        assert_eq!(exact(&p.x, &p.weight), [129.5, 3.]);
        let row = compare("short", "fc", &p, None);
        assert_eq!((&row["ran"], &row["values"]), (&json!(1), &json!(2)));
        let lines = &row["lines"];
        // The nearest number to 129.5 is 130 (error 0.5); 4 is not the nearest to 3.
        assert_eq!(lines["mlx"], json!({"other":1,"squares":1.25,"sum":1.5}));
        for name in ["fp32", "once"] {
            assert_eq!(lines[name], json!({"other":0,"squares":0.25,"sum":0.5}));
        }
        assert_eq!(compared(1), [0]);
        assert_eq!(compared(16).len(), 16);
        assert!(kept(2047).iter().all(|r| compared(2047).contains(r)));
    });
}
