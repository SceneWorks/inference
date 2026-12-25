//! Compares every product of the BF16 draft, and every operation between them, with its exact value, on the real weights and on the
//! inputs that the frozen cases give it. It accepts nothing.
use super::super::record::exact as record;
use super::*;
use crate::primitives::nn::input_ids;
use crate::primitives::projection::Projection;
use mlx_layers::exec_policy::materialize_all;
use record::{Line, CASES};

#[path = "exact/steps.rs"]
pub(crate) mod steps;

pub(in super::super) const POLICY: &str = "glimmer-draft-native-mlx-q8-exact-cv-v1";

/// Rows of one product that are compared, beside the three that the reference keeps.
const ROWS: i32 = 16;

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

/// `a` as `T` in logical order, on the CPU. Metal has no FP64, and `nn::contiguous` and
/// `to_f32_host` copy on the process's default device whatever stream is in scope.
fn host<T: mlx_rs::ArrayElement + Copy>(a: &Array) -> Vec<T> {
    let cpu = mlx_rs::Stream::cpu();
    let a = a.as_dtype_device(T::DTYPE, &cpu).unwrap();
    // SAFETY: MLX writes a new owned array into `copy` on success, and `Array` frees it.
    let copy = unsafe {
        let mut copy = mlx_sys::mlx_array_new();
        let status = mlx_sys::mlx_contiguous(&mut copy, a.as_ptr(), false, cpu.as_ptr());
        assert_eq!(status, 0, "no row-major copy on the CPU");
        Array::from_ptr(copy)
    };
    copy.as_slice::<T>().to_vec()
}

/// `x · weightᵀ` in `T` on the CPU. BF16 factors make every term exact in FP64.
fn cpu_product<T: mlx_rs::ArrayElement + Copy>(x: &Array, weight: &Array) -> Vec<T> {
    let cpu = mlx_rs::Stream::cpu();
    let wide = |a: &Array| a.as_dtype_device(T::DTYPE, &cpu).unwrap();
    let weight = wide(weight).transpose_device(&cpu).unwrap();
    host(&wide(x).matmul_device(&weight, &cpu).unwrap())
}

fn exact(x: &Array, weight: &Array) -> Vec<f64> {
    cpu_product(x, weight)
}

/// The rows of `p`'s input that the reference keeps.
fn kept_input(p: &Product) -> Array {
    let at = kept(p.ran).map(|r| p.rows.iter().position(|&q| q == r).unwrap() as i32);
    let at = Array::from_slice(&at, &[3]);
    p.x.take_axis_device(&at, 0, mlx_rs::Stream::cpu()).unwrap()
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
    let y: Vec<f32> = host(&p.y);
    let fp32: Vec<f32> = cpu_product::<f32>(&p.x, &p.weight)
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

/// The products of every case, and the steps between them.
fn measure(proof: &NativeProof, model: &CausalLm, block: &BlockDraft) -> [Vec<Value>; 2] {
    let BlockDraft::DFlash2(draft) = block else {
        panic!("expected DFlash2")
    };
    let (mut out, mut between) = (Vec::new(), Vec::new());
    for (case, end, len, anchor) in super::super::body::CASES {
        assert!(CASES.contains(&case));
        PRODUCTS.set(Some(Vec::new()));
        steps::begin();
        let taps = super::super::body::taps(block, end);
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
        between.extend(steps::finish(case));
        for (name, p) in names.iter().zip(products) {
            materialize_all([&p.x, &p.y]).unwrap();
            let reference = match name.split_once("_context_v") {
                _ if name == "fc" => Some((kept_input(&p), plane(proof, case, "context_fc", 3))),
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
    [out, between]
}

pub(in super::super) fn diagnostic(provider: &LlamaProvider, proof: &NativeProof) -> Value {
    let Decoder::Causal(model) = &provider.model else {
        panic!("expected Glimmer decoder")
    };
    assert!(model.decodes_by_row() && provider.adapter_identity().is_none());
    let draft = &provider.block_draft.as_ref().unwrap().model;
    let [products, steps] = measure(proof, model, draft);
    record::generation(products, steps)
}

/// Small whole numbers: every sum is exact in FP32, and only the last rounding can differ.
/// The CPU does all of it, also where Metal is the default device, as in the real run.
#[test]
fn a_product_is_compared_with_its_exact_value() {
    let cpu = mlx_rs::Stream::cpu();
    let bf16 = |v: &[f32], shape: &[i32]| {
        let a = Array::from_slice(v, shape);
        a.as_dtype_device(Dtype::Bfloat16, &cpu).unwrap()
    };
    // 128 + 1 + 1/2 lies between two BF16 numbers, and 3 is one.
    let p = Product {
        weight: bf16(&[128., 1., 0.5, 1., 1., 1.], &[2, 3]),
        x: bf16(&[1.; 3], &[1, 3]),
        y: bf16(&[130., 4.], &[1, 2]),
        rows: vec![0],
        ran: 1,
    };
    assert_eq!(exact(&p.x, &p.weight), [129.5, 3.]);
    let kept_rows = [130., 3.].repeat(3);
    let row = compare("short", "fc", &p, Some((kept_input(&p), kept_rows)));
    assert_eq!((&row["ran"], &row["values"]), (&json!(1), &json!(2)));
    let lines = &row["lines"];
    // The nearest number to 129.5 is 130 (error 0.5); 4 is not the nearest to 3.
    let [wrong, wrong_kept] =
        [1, 3].map(|n| json!({"other":n,"squares":1.25*n as f64,"sum":1.5*n as f64}));
    let [once, once_kept] =
        [1, 3].map(|n| json!({"other":0,"squares":0.25*n as f64,"sum":0.5*n as f64}));
    assert_eq!((&lines["mlx"], &lines["mlx_kept"]), (&wrong, &wrong_kept));
    assert_eq!((&lines["fp32"], &lines["once"]), (&once, &once));
    assert_eq!(
        (&lines["reference_kept"], &lines["once_kept"]),
        (&once_kept, &once_kept)
    );
    // A transposed view reads back in logical order.
    let turned = p.weight.transpose_device(&cpu).unwrap();
    assert_eq!(host::<f32>(&turned), [128., 1., 1., 1., 0.5, 1.]);
    assert_eq!(compared(1), [0]);
    assert_eq!(compared(16).len(), 16);
    assert!(kept(2047).iter().all(|r| compared(2047).contains(r)));
}
