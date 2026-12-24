//! The Glimmer draft's V product, attention and `o` product against FP64, with seeded operands and
//! no weights. Two sides take the same operands: MLX's route, as `DraftLayer::attend` runs it, and
//! the arithmetic of `scripts/ci/glimmer_draft_reference_model.py` (FP32 sums, one rounding), here
//! on the CPU. The numbers are printed for a decision and have no limit: a pass says nothing about
//! them.
use super::{bf16, f32, sdpa, AttnMask, Projection};
use crate::error::Result;
use half::bf16 as Half;
use mlx_layers::exec_policy::MlxExecPolicy;
use mlx_layers::gen_core::exec_policy::ExecPolicy as _;
use mlx_rs::ops::{matmul, softmax_axis};
use mlx_rs::{Array, Dtype, Stream};
use std::time::Instant;

const HIDDEN: i32 = 6656;
const HEADS: i32 = 32;
const KV_HEADS: i32 = 8;
const DIM: i32 = 128;
const ROWS: i32 = 16;
const WINDOW: i32 = 2048;
const SEEDS: u64 = 4;
/// Each witness and its keys: the context rows, then the block's.
const CASES: [(&str, i32); 3] = [
    ("short", 11 + 16),
    ("budget", 37 + 5),
    ("window", 2047 + 16),
];

fn noise(seed: &mut u64, shape: &[i32], scale: f32) -> Result<Array> {
    *seed += 1;
    let key = mlx_rs::random::key(*seed)?;
    let a = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?;
    let a = bf16(&a.multiply(Array::from_f32(scale))?)?;
    a.eval()?;
    Ok(a)
}

fn cpu<T>(f: impl FnOnce() -> Result<T>) -> Result<T> {
    mlx_rs::with_new_default_stream(Stream::cpu(), f)
}

/// `[B, heads, rows, DIM]` from `[1, rows, heads * DIM]`, and back.
fn split(a: &Array, heads: i32) -> Result<Array> {
    let a = a.reshape(&[1, -1, heads, DIM])?;
    Ok(a.transpose_axes(&[0, 2, 1, 3])?)
}
fn join(a: &Array) -> Result<Array> {
    let a = a.transpose_axes(&[0, 2, 1, 3])?;
    Ok(a.reshape(&[1, -1, HEADS * DIM])?)
}

/// What a query may see: a block row reads the context inside the window, and the whole block.
fn mask(keys: i32) -> Result<Option<Array>> {
    let context = keys - ROWS;
    if keys <= WINDOW {
        return Ok(None);
    }
    let data: Vec<f32> = (0..ROWS * keys)
        .map(|n| (n / keys, n % keys))
        .map(|(i, j)| {
            if j >= context || i + context - j < WINDOW {
                0.
            } else {
                -1e30
            }
        })
        .collect();
    Ok(Some(bf16(&Array::from_slice(&data, &[1, 1, ROWS, keys]))?))
}

/// The reference's sums at `wide`: the exact side at FP64, and the reference itself at FP32.
fn product(x: &Array, weight: &Array, wide: Dtype) -> Result<Array> {
    Ok(matmul(x.as_dtype(wide)?, weight.as_dtype(wide)?.t())?)
}
fn attention(q: &Array, k: &Array, v: &Array, mask: Option<&Array>, wide: Dtype) -> Result<Array> {
    let keys = k.shape()[2];
    let groups = HEADS / KV_HEADS;
    let q = q.as_dtype(wide)?.reshape(&[KV_HEADS, groups * ROWS, DIM])?;
    let [k, v] = [k, v].map(|a| a.as_dtype(wide)?.reshape(&[KV_HEADS, keys, DIM]));
    let scale = Array::from_f32((DIM as f32).powf(-0.5)).as_dtype(wide)?;
    let mut scores = matmul(&q, k?.transpose_axes(&[0, 2, 1])?)?.multiply(scale)?;
    if let Some(mask) = mask {
        scores = scores
            .reshape(&[KV_HEADS, groups, ROWS, keys])?
            .add(mask.as_dtype(wide)?)?
            .reshape(&[KV_HEADS, groups * ROWS, keys])?;
    }
    let out = matmul(softmax_axis(&scores, -1, true)?, v?)?;
    Ok(out.reshape(&[1, HEADS, ROWS, DIM])?)
}

/// The exact values, and the nearest BF16 to each: the operand of the next exact stage.
struct Exact {
    values: Vec<f64>,
    nearest: Array,
}

fn exact(a: Array) -> Result<Exact> {
    let shape = a.shape().to_vec();
    let a = a.reshape(&[-1])?;
    a.eval()?;
    let values = a.as_slice::<f64>().to_vec();
    let nearest: Vec<Half> = values.iter().map(|v| Half::from_f64(*v)).collect();
    let nearest = Array::from_slice(&nearest, &shape);
    Ok(Exact { values, nearest })
}

fn host(a: &Array) -> Result<Vec<f64>> {
    // Flattening also copies a transposed view into row order.
    let a = f32(a)?.reshape(&[-1])?;
    a.eval()?;
    Ok(a.as_slice::<f32>().iter().map(|v| f64::from(*v)).collect())
}

fn sum(v: impl Iterator<Item = f64>) -> f64 {
    v.map(|v| v * v).sum()
}

/// One stage over all seeds. Both sides get the same operands.
#[derive(Default)]
struct Stage {
    size: f64,
    /// The squared error that rounding the exact value once must leave.
    ideal: f64,
    count: usize,
    differ: usize,
    sides: [Side; 3],
}
#[derive(Default)]
struct Side {
    error: f64,
    along: f64,
    not_nearest: usize,
}

impl Stage {
    fn add(&mut self, exact: &Exact, sides: &[&Array]) -> Result<()> {
        let nearest = host(&exact.nearest)?;
        self.size += sum(exact.values.iter().copied());
        self.ideal += sum(nearest.iter().zip(&exact.values).map(|(n, e)| n - e));
        self.count += nearest.len();
        let sides = sides.iter().map(|a| host(a)).collect::<Result<Vec<_>>>()?;
        self.differ += sides[0]
            .iter()
            .zip(&sides[1])
            .filter(|(a, b)| a != b)
            .count();
        for (side, values) in self.sides.iter_mut().zip(&sides) {
            assert_eq!(values.len(), exact.values.len());
            assert!(values.iter().all(|v| v.is_finite()));
            side.error += sum(values.iter().zip(&exact.values).map(|(v, e)| v - e));
            let along = values.iter().zip(&exact.values).map(|(v, e)| (v - e) * e);
            side.along += along.sum::<f64>();
            side.not_nearest += values.iter().zip(&nearest).filter(|(v, n)| v != n).count();
        }
        Ok(())
    }

    fn print(&self, case: &str, stage: &str, names: &[&str]) {
        for (name, side) in names.iter().zip(&self.sides) {
            println!(
                "draft attention {case} {stage} {name}: rms error {:.4e} of the output, {:.4} times \
                 one rounding; not the nearest BF16 {:.4}%; gain {:+.2e}",
                (side.error / self.size).sqrt(),
                (side.error / self.ideal).sqrt(),
                100. * side.not_nearest as f64 / self.count as f64,
                side.along / self.size,
            );
        }
        println!(
            "draft attention {case} {stage}: MLX and the reference differ in {:.4}% of {} values",
            100. * self.differ as f64 / self.count as f64,
            self.count
        );
    }
}

/// Relative RMS distance of each row of `a` from the exact chain.
fn row_errors(a: &Array, exact: &Exact) -> Result<Vec<f64>> {
    let (a, e) = (host(a)?, host(&exact.nearest)?);
    let rows = a
        .chunks_exact(HIDDEN as usize)
        .zip(e.chunks_exact(HIDDEN as usize));
    Ok(rows
        .map(|(a, e)| (sum(a.iter().zip(e).map(|(a, e)| a - e)) / sum(e.iter().copied())).sqrt())
        .collect())
}

fn run_case(case: &str, keys: i32, seed: &mut u64) -> Result<()> {
    let [mut values, mut attended, mut projected] = [(); 3].map(|()| Stage::default());
    let mut chains = [Vec::new(), Vec::new()];
    let mask = mask(keys)?;
    let additive = mask.as_ref().map_or(AttnMask::None, AttnMask::Additive);
    let dense = |seed: &mut u64, out, input| -> Result<(Array, Projection)> {
        let weight = noise(seed, &[out, input], 0.02)?;
        let bias = None;
        Ok((weight.clone(), Projection::Dense { weight, bias }))
    };
    let mlx_attention =
        |q: &Array, k: &Array, v: &Array| sdpa(q, k, v, (DIM as f32).powf(-0.5), additive);
    for _ in 0..SEEDS {
        let (v_weight, v_proj) = dense(seed, KV_HEADS * DIM, HIDDEN)?;
        let (o_weight, o_proj) = dense(seed, HIDDEN, HEADS * DIM)?;
        // The recorded rows have a few much larger columns, queries and keys near one, and scores
        // that spread by about 2.7 over the keys.
        let gain: Vec<f32> = (0..HIDDEN)
            .map(|i| if i % 997 == 5 { 30. } else { 1. })
            .collect();
        let x = noise(seed, &[1, keys, HIDDEN], 0.15)?;
        let x = bf16(&f32(&x)?.multiply(Array::from_slice(&gain, &[1, 1, HIDDEN]))?)?;
        let q = noise(seed, &[1, HEADS, ROWS, DIM], 1.9)?;
        let k = noise(seed, &[1, KV_HEADS, keys, DIM], 1.4)?;
        mlx_rs::transforms::eval([&x])?;

        // One stage at a time, from the same operands.
        let v = cpu(|| exact(product(&x, &v_weight, Dtype::Float64)?))?;
        let mlx_v = v_proj.forward(&x)?;
        let reference_v = cpu(|| bf16(&product(&x, &v_weight, Dtype::Float32)?))?;
        values.add(&v, &[&mlx_v, &reference_v])?;

        let wide = |v: &Array, wide| attention(&q, &k, &split(v, KV_HEADS)?, mask.as_ref(), wide);
        let a = cpu(|| exact(join(&wide(&v.nearest, Dtype::Float64)?)?))?;
        let mlx_a = join(&mlx_attention(&q, &k, &split(&v.nearest, KV_HEADS)?)?)?;
        let reference_a = cpu(|| bf16(&join(&wide(&v.nearest, Dtype::Float32)?)?))?;
        // Would FP32 operands, which take MLX's other attention kernels, change anything?
        let [q32, k32, v32] = [&q, &k, &split(&v.nearest, KV_HEADS)?].map(f32);
        let mlx_a32 = bf16(&join(&mlx_attention(&q32?, &k32?, &v32?)?)?)?;
        attended.add(&a, &[&mlx_a, &reference_a, &mlx_a32])?;

        let o = cpu(|| exact(product(&a.nearest, &o_weight, Dtype::Float64)?))?;
        let mlx_o = o_proj.forward(&a.nearest)?;
        let reference_o = cpu(|| bf16(&product(&a.nearest, &o_weight, Dtype::Float32)?))?;
        projected.add(&o, &[&mlx_o, &reference_o])?;

        // All three, where each side reads its own rounded results.
        let mlx_chain = join(&mlx_attention(&q, &k, &split(&mlx_v, KV_HEADS)?)?)?;
        let mlx_chain = o_proj.forward(&mlx_chain)?;
        let reference_chain = cpu(|| {
            let a = bf16(&join(&wide(&reference_v, Dtype::Float32)?)?)?;
            bf16(&product(&a, &o_weight, Dtype::Float32)?)
        })?;
        for (errors, out) in chains.iter_mut().zip([&mlx_chain, &reference_chain]) {
            errors.extend(row_errors(out, &o)?);
        }
        mlx_rs::memory::clear_cache();
    }
    values.print(case, "V", &["MLX", "reference"]);
    attended.print(
        case,
        "attention",
        &["MLX", "reference", "MLX with FP32 operands"],
    );
    projected.print(case, "o", &["MLX", "reference"]);
    for (name, errors) in ["MLX", "reference"].iter().zip(&mut chains) {
        errors.sort_by(f64::total_cmp);
        println!(
            "draft attention {case} V to o {name}: relative RMSE per row against the exact chain, \
             median {:.5} largest {:.5} over {} rows",
            errors[errors.len() / 2],
            errors[errors.len() - 1],
            errors.len()
        );
    }
    Ok(())
}

/// What the release at the end of a prefill costs: the wait, the clear, and the first pass that
/// must allocate its buffers again. `rows` is the length of the last piece.
fn time_release(rows: i32) -> Result<()> {
    let pass = || -> Result<f64> {
        let start = Instant::now();
        // The buffers of a piece's and a step's largest planes, all alive at once.
        let planes: Vec<Array> = (0..11)
            .flat_map(|i| [(rows, i), (1, i), (4, i)])
            .map(|(rows, i)| Array::full::<f32>(&[rows, 19_968 + i], Array::from_f32(1.)))
            .collect::<std::result::Result<_, _>>()?;
        MlxExecPolicy::new().materialize_all(&planes)?;
        Ok(start.elapsed().as_secs_f64())
    };
    let mut samples = [(); 4].map(|()| Vec::new());
    for _ in 0..15 {
        pass()?;
        let warm = pass()?;
        let held = mlx_rs::memory::get_cache_memory();
        let start = Instant::now();
        MlxExecPolicy::new().synchronize()?;
        let wait = start.elapsed().as_secs_f64();
        mlx_rs::memory::clear_cache();
        let clear = start.elapsed().as_secs_f64() - wait;
        let cold = pass()?;
        for (all, new) in samples.iter_mut().zip([wait, clear, warm, cold]) {
            all.push(new);
        }
        if samples[0].len() == 15 {
            println!("draft attention release after {rows} rows: {held} bytes cached");
        }
    }
    let [wait, clear, warm, cold] = samples.map(|mut s| {
        s.sort_by(f64::total_cmp);
        s[s.len() / 2] * 1e3
    });
    println!(
        "draft attention release after {rows} rows: wait {wait:.3} ms, clear {clear:.3} ms, next \
         pass {warm:.3} ms with its buffers and {cold:.3} ms without"
    );
    Ok(())
}

/// Manual only. It needs about 1 GB and no files.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_draft_attention_against_fp64() -> Result<()> {
    let mut seed = 0;
    for (case, keys) in CASES {
        run_case(case, keys, &mut seed)?;
    }
    for rows in [28, 128, 512] {
        time_release(rows)?;
    }
    println!(
        "draft attention peak allocated {} bytes",
        mlx_rs::memory::get_peak_memory()
    );
    crate::model_inference_device::record_model_inference_device();
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::block_draft::attention_probe::glimmer_draft_attention_against_fp64");
    Ok(())
}
