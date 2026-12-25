//! Fixed-order products against the current routes, at Glimmer's shapes with seeded weights. The
//! bits are asserted. The times and the errors against FP64 sums are printed for a decision: they
//! have no limit here, so a pass says nothing about them.
use super::*;
use crate::glimmer_q8::each_row;
use crate::Projection;
use mlx_rs::ops::{indexing::TryIndexOp, matmul, quantized_matmul};
use std::time::Instant;

#[path = "../../../../../llm/test-support/glimmer_app_build.rs"]
mod app_build;

/// `(name, outputs, inputs, packed in the Q8 build)`, in the order a layer runs them.
const LAYER: [(&str, i32, i32, bool); 8] = [
    ("q", 4096, 6656, true),
    ("k", 256, 6656, true),
    ("v", 256, 6656, true),
    ("gate", 4096, 6656, true),
    ("o", 6656, 4096, false),
    ("mlp gate", 19_968, 6656, true),
    ("up", 19_968, 6656, true),
    ("down", 6656, 19_968, false),
];
const HEAD: (&str, i32, i32, bool) = ("head", 202_048, 6656, true);
const LAYERS: i32 = 52;
/// Resident layers. Together they are far larger than the GPU's cache, so a chain over them reads
/// its weights from memory as a real step does.
const LOADED: usize = 2;
const SAMPLES: usize = 15;
const BF16: Dtype = Dtype::Bfloat16;
/// The longest piece of a prompt, and shorter ones: the first two, and short last ones.
const PIECE: i32 = 512;
const PIECES: [i32; 6] = [1, 28, 57, 128, 384, PIECE];

const fn tile(rows: i32, outputs: i32) -> Tile {
    Tile { rows, outputs }
}
const STEP_TILES: [Tile; 3] = [tile(8, 4), tile(8, 8), tile(8, 16)];
const PIECE_TILES: [Tile; 6] = [
    tile(8, 4),
    tile(8, 8),
    tile(16, 2),
    tile(16, 4),
    tile(32, 1),
    tile(32, 2),
];

/// The tiles whose sums can stay in a thread's registers for a step of `rows`.
fn step_tiles(rows: i32) -> impl Iterator<Item = Tile> {
    STEP_TILES
        .into_iter()
        .filter(move |t| t.outputs * rows <= 64)
}

enum Weight {
    Dense(Array),
    /// The matrix, and its scales and biases in FP32 with a leading axis.
    Packed(Projection, [Array; 2]),
}

impl Weight {
    fn new(seed: &mut u64, (_, n, k, packed): (&str, i32, i32, bool)) -> Result<Self> {
        // Building a matrix leaves its halves in the cache.
        mlx_rs::memory::clear_cache();
        if !packed {
            return Ok(Self::Dense(dense_noise(seed, n, k)?));
        }
        let q = affine_noise(seed, n, k)?;
        let wide = [
            q.scales.as_dtype(Dtype::Float32)?.expand_dims(0)?,
            q.biases.as_dtype(Dtype::Float32)?.expand_dims(0)?,
        ];
        mlx_rs::transforms::eval(&wide)?;
        Ok(Self::Packed(Projection::Quantized(q), wide))
    }

    fn matrix(&self) -> Matrix<'_> {
        match self {
            Self::Dense(w) => Matrix::Dense(w),
            Self::Packed(Projection::Quantized(q), _) => Matrix::Affine(q),
            Self::Packed(..) => unreachable!(),
        }
    }

    fn width(&self) -> i32 {
        match self.matrix() {
            Matrix::Dense(w) => w.shape()[1],
            Matrix::Affine(q) => q.weight.shape()[1] * 4,
            Matrix::Fractional(_) => unreachable!("the step probe times INT4"),
        }
    }

    fn bytes(&self) -> usize {
        match self.matrix() {
            Matrix::Dense(w) => w.nbytes(),
            Matrix::Affine(q) => q.weight.nbytes() + q.scales.nbytes() + q.biases.nbytes(),
            Matrix::Fractional(_) => unreachable!("the step probe times INT4"),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    /// MLX's one-row kernel for each row, submitted after each packed product: the Q8 build's
    /// route before the fixed-order product.
    ByRow,
    /// [`Route::ByRow`] in one submission and with FP32 scales prepared once.
    ByRowUnsynced,
    /// MLX's kernel for all rows, with activations of this type. The BF16 build runs it today.
    Batched(Dtype),
    Block(Tile),
    /// No product: the operations that chain two products.
    Links,
}

/// The FP32 sums of the one-row packed kernel.
fn by_row_sums(q: &QuantizedLinear, [scales, biases]: &[Array; 2], x: &Array) -> Result<Array> {
    let k = *x.shape().last().expect("a width");
    Ok(quantized_matmul(
        x.reshape(&[-1, 1, k])?.as_dtype(Dtype::Float32)?,
        q.weight.expand_dims(0)?,
        scales,
        Some(biases),
        true,
        GROUP_SIZE,
        8,
    )?)
}

/// MLX's several-row packed product in the type of `x`.
fn batched(q: &QuantizedLinear, wide: &[Array; 2], x: &Array) -> Result<Array> {
    let [scales, biases] = if x.dtype() == BF16 {
        [q.scales.clone(), q.biases.clone()]
    } else {
        [wide[0].squeeze_axes(&[0])?, wide[1].squeeze_axes(&[0])?]
    };
    Ok(quantized_matmul(
        x,
        &q.weight,
        scales,
        Some(&biases),
        true,
        GROUP_SIZE,
        8,
    )?)
}

fn run(route: Route, weight: &Weight, head: bool, x: &Array) -> Result<Array> {
    let [b, s, _] = *x.shape() else {
        unreachable!()
    };
    Ok(match (route, weight) {
        (Route::Links, _) => x.clone(),
        (Route::Block(tile), _) => product(weight.matrix(), x, tile, BF16)?,
        (Route::Batched(dtype), Weight::Dense(w)) => dense_batched(w, x, dtype)?.as_dtype(BF16)?,
        (_, Weight::Dense(w)) => each_row(x, |_, x| matmul(x, w.t()).map_err(Error::from))?,
        (Route::Batched(dtype), Weight::Packed(Projection::Quantized(q), wide)) => {
            batched(q, wide, &x.as_dtype(dtype)?)?.as_dtype(BF16)?
        }
        (_, Weight::Packed(p, _)) if head => each_row(x, |_, x| p.forward(x))?,
        (Route::ByRow, Weight::Packed(Projection::Quantized(q), _)) => {
            let y = quantized_matmul(
                x.reshape(&[-1, 1, q.weight.shape()[1] * 4])?,
                q.weight.expand_dims(0)?,
                q.scales.expand_dims(0)?,
                Some(&q.biases.expand_dims(0)?),
                true,
                GROUP_SIZE,
                8,
            )?;
            let y = y.reshape(&[b, s, -1])?;
            crate::exec_policy::async_eval([&y])?;
            y
        }
        (Route::ByRowUnsynced, Weight::Packed(Projection::Quantized(q), wide)) => {
            by_row_sums(q, wide, x)?
                .as_dtype(BF16)?
                .reshape(&[b, s, -1])?
        }
        _ => unreachable!(),
    })
}

/// Seconds for `weights`, `passes` times in order. Each input waits for the output before it.
fn chain(route: Route, weights: &[(&Weight, bool)], passes: usize, x: &Array) -> Result<f64> {
    let inputs = weights
        .iter()
        .map(|(w, _)| Ok(x.try_index((.., .., ..w.width()))?))
        .collect::<Result<Vec<_>>>()?;
    mlx_rs::transforms::eval(&inputs)?;
    let zero = Array::from_slice(&[bf16::ZERO], &[1]);
    let started = Instant::now();
    let mut link = zero.clone();
    for _ in 0..passes {
        for ((weight, head), x) in weights.iter().zip(&inputs) {
            let y = run(route, weight, *head, &x.add(&link)?)?;
            link = y.try_index((.., ..1, ..1))?.multiply(&zero)?;
        }
    }
    link.eval()?;
    let seconds = started.elapsed().as_secs_f64();
    assert_eq!(link.reshape(&[-1])?.as_slice::<bf16>()[0], bf16::ZERO);
    Ok(seconds)
}

/// Median seconds of one pass for each route, the routes taking turns.
fn times(
    routes: &[Route],
    weights: &[(&Weight, bool)],
    x: &Array,
    samples: usize,
) -> Result<Vec<f64>> {
    let rows = x.shape()[1] as usize;
    let bytes: usize = weights.iter().map(|(w, _)| w.bytes()).sum();
    let passes = (1usize << 30).div_ceil(bytes * rows.min(8)).min(32);
    let mut seconds = vec![Vec::new(); routes.len()];
    for sample in 0..=samples {
        for (route, seconds) in routes.iter().zip(&mut seconds) {
            let pass = chain(*route, weights, passes, x)? / passes as f64;
            // The first turn compiles the kernels.
            if sample > 0 {
                seconds.push(pass);
            }
        }
    }
    Ok(seconds
        .into_iter()
        .map(|mut s| {
            s.sort_by(f64::total_cmp);
            s[samples / 2]
        })
        .collect())
}

fn same_bits(a: &Array, b: &Array) -> Result<bool> {
    let word = |a: &Array| a.reshape(&[-1])?.view::<u16>();
    Ok(word(a)?.array_eq(&word(b)?, None)?.item::<bool>())
}

/// A row keeps the bits it has alone at every position of one to eight rows, whatever the other
/// rows hold, and for every number of outputs in a SIMD group.
fn check_rows(name: &str, weight: &Weight, seed: &mut u64) -> Result<()> {
    const MOST: i32 = 8;
    let k = weight.width();
    let one = row_noise(seed, 1, k)?;
    let lone = product(weight.matrix(), &one, TILE, BF16)?;
    lone.eval()?;
    let other = row_noise(seed, MOST, k)?;
    let fill =
        |v: f32| Array::from_slice(&vec![bf16::from_f32(v); (MOST * k) as usize], &[MOST, k]);
    let neighbors = [
        ("noise", other.clone()),
        ("zeros", fill(0.)),
        (
            "large",
            other.multiply(Array::from_slice(&[bf16::from_f32(1e20)], &[1]))?,
        ),
        ("nan", fill(f32::NAN)),
    ];
    let mut checked = 0;
    for rows in 1..=MOST {
        for (kind, others) in &neighbors {
            for at in 0..rows {
                let parts = (0..rows)
                    .map(|i| {
                        if i == at {
                            Ok(one.clone())
                        } else {
                            let ids = Array::from_slice(&[i], &[1]);
                            Ok(others.take_axis(&ids, 0)?)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let x = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 0)?;
                for tile in step_tiles(rows) {
                    let y = product(weight.matrix(), &x, tile, BF16)?;
                    assert!(
                        same_bits(&y.try_index((at..at + 1, ..))?, &lone)?,
                        "{name}: row {at} of {rows} with {kind}, {tile:?}"
                    );
                    checked += 1;
                }
            }
        }
    }
    // The GPU's arithmetic is the contract's, at the real width.
    let n = lone.shape()[1];
    let ids = (0..16).chain(n - 16..n).collect::<Vec<_>>();
    let ids = Array::from_slice(&ids, &[ids.len() as i32]);
    let pick = |a: &Array| -> Result<Array> {
        let a = a.take_axis(&ids, 0)?;
        a.eval()?;
        Ok(a)
    };
    let row = one.as_slice::<bf16>();
    let expected = match weight.matrix() {
        Matrix::Dense(w) => reference(Matrix::Dense(&pick(w)?), row),
        Matrix::Affine(q) => {
            let q = QuantizedLinear {
                weight: pick(&q.weight)?,
                scales: pick(&q.scales)?,
                biases: pick(&q.biases)?,
                group_size: q.group_size,
                bits: q.bits,
                bias: None,
            };
            reference(Matrix::Affine(&q), row)
        }
        Matrix::Fractional(_) => unreachable!("the step probe checks INT4"),
    };
    assert!(expected.iter().any(|v| v & 0x7fff != 0), "{name}: all zero");
    let actual = lone.take_axis(&ids, 1)?.reshape(&[-1])?;
    assert_eq!(bits(&actual)?, expected, "{name}: reference");
    let plain = noise(seed, [1, k], 1.)?;
    let block = product(weight.matrix(), &plain, TILE, BF16)?;
    let current = run(
        Route::ByRow,
        weight,
        name == "head",
        &plain.reshape(&[1, 1, k])?,
    )?;
    let differ = bits(&current)?
        .iter()
        .zip(bits(&block)?)
        .filter(|(a, b)| **a != *b)
        .count();
    println!(
        "block_gemv rows {name} {n}x{k}: {checked} placements exact; {differ} of {n} outputs differ \
         from the current one-row product"
    );
    Ok(())
}

/// A piece of a prompt keeps its bits when it is read again. The fixed-order kernel gives each of
/// its rows the bits of a one-row step; MLX's batched kernels are only counted here.
fn check_piece(name: &str, weight: &Weight, seed: &mut u64) -> Result<()> {
    let k = weight.width();
    let x = row_noise(seed, PIECE, k)?;
    let full = product(weight.matrix(), &x, TILE, BF16)?;
    for row in [0, 127, PIECE - 1] {
        let lone = product(
            weight.matrix(),
            &x.try_index((row..row + 1, ..))?,
            TILE,
            BF16,
        )?;
        assert!(
            same_bits(&lone, &full.try_index((row..row + 1, ..))?)?,
            "{name}: row {row}"
        );
    }
    // The same rows at another place in a larger buffer.
    let shifted = concatenate_axis(&[&row_noise(seed, 3, k)?, &x], 0)?;
    shifted.eval()?;
    for rows in PIECES {
        let piece = x.try_index((..rows, ..))?;
        let expected = full.try_index((..rows, ..))?;
        for tile in PIECE_TILES {
            let y = product(weight.matrix(), &piece, tile, BF16)?;
            assert!(same_bits(&y, &expected)?, "{name}: {rows} rows, {tile:?}");
        }
        for dtype in [BF16, Dtype::Float32] {
            let read = |x: &Array| -> Result<Array> {
                let y = run(
                    Route::Batched(dtype),
                    weight,
                    false,
                    &x.reshape(&[1, rows, k])?,
                )?;
                y.eval()?;
                Ok(y)
            };
            let first = read(&piece)?;
            let again = read(&piece)?;
            let moved = read(&shifted.try_index((3..3 + rows, ..))?)?;
            println!(
                "block_gemv piece {name} rows={rows} batched {dtype:?}: repeats={} at another offset={}",
                same_bits(&first, &again)?,
                same_bits(&first, &moved)?
            );
        }
    }
    println!("block_gemv piece {name}: every tile and length exact");
    Ok(())
}

/// Errors against sums taken in FP64, in which every product is exact: 64 outputs of 8 rows in a
/// full piece. The errors are reported, not enforced.
fn report_errors(
    seed: &mut u64,
    matrix: &str,
    [n, k]: [i32; 2],
    weight: impl Fn(usize, usize) -> f64,
    routes: impl Fn(&Array) -> Result<Vec<(&'static str, Array)>>,
) -> Result<()> {
    const ROWS: i32 = 8;
    let plain = noise(seed, [PIECE, k], 1.)?;
    // Some features of real hidden states are far larger than the rest.
    let gain: Vec<bf16> = (0..k)
        .map(|i| bf16::from_f32(if i % 997 == 5 { 200. } else { 1. }))
        .collect();
    let outliers = plain.multiply(Array::from_slice(&gain, &[1, k]))?;
    let ids = error_ids(n);
    for (kind, x) in [("plain", plain), ("outliers", outliers)] {
        x.eval()?;
        let mut exact = Vec::new();
        for row in host(&x.try_index((..ROWS, ..))?)?.chunks_exact(k as usize) {
            for output in 0..64 {
                let sum = |(i, x): (usize, &f32)| weight(output, i) * f64::from(*x);
                exact.push(row.iter().enumerate().map(sum).sum::<f64>());
            }
        }
        let rms = |v: &mut dyn Iterator<Item = f64>| {
            (v.map(|v| v * v).sum::<f64>() / exact.len() as f64).sqrt()
        };
        let size = rms(&mut exact.iter().copied());
        for (route, sums) in routes(&x)? {
            let sums = sums.try_index((..ROWS, ..))?.take_axis(&ids, 1)?;
            let (rounded, sums) = (host(&sums.as_dtype(BF16)?)?, host(&sums)?);
            let error = |v: &[f32]| rms(&mut v.iter().zip(&exact).map(|(v, e)| f64::from(*v) - e));
            let largest = sums
                .iter()
                .zip(&exact)
                .map(|(v, e)| (f64::from(*v) - e).abs())
                .fold(0., f64::max);
            let wrong = rounded
                .iter()
                .zip(&exact)
                .filter(|(v, e)| **v != bf16::from_f64(**e).to_f32())
                .count();
            println!(
                "block_gemv error (reported, not enforced) {matrix} {kind} {route}: rms={:.3e} \
                 largest={:.3e} after BF16 rms={:.3e} (all over the rms output); {wrong} of {} not the nearest BF16",
                error(&sums) / size,
                largest / size,
                error(&rounded) / size,
                exact.len()
            );
        }
    }
    Ok(())
}

fn host(a: &Array) -> Result<Vec<f32>> {
    // Flattening also copies a transposed view into row order.
    let a = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
    a.eval()?;
    Ok(a.as_slice::<f32>().to_vec())
}

fn error_ids(n: i32) -> Array {
    let ids = (0..32).chain(n - 32..n).collect::<Vec<_>>();
    Array::from_slice(&ids, &[64])
}

/// A packed matrix with zero points like a real checkpoint's: codes spread about zero.
fn check_packed_error(seed: &mut u64) -> Result<()> {
    let (n, k) = (19_968, 6656);
    let mut q = affine_noise(seed, n, k)?;
    q.scales = q.scales.abs()?;
    q.biases = q
        .scales
        .multiply(Array::from_slice(&[bf16::from_f32(-127.5)], &[1]))?;
    let wide = [&q.scales, &q.biases].map(|a| a.as_dtype(Dtype::Float32));
    let [scales, biases] = wide;
    let wide = [scales?.expand_dims(0)?, biases?.expand_dims(0)?];
    mlx_rs::transforms::eval([&q.scales, &q.biases, &wide[0], &wide[1]])?;
    let ids = error_ids(n);
    let (words, scales, biases) = (
        q.weight.take_axis(&ids, 0)?,
        host(&q.scales.take_axis(&ids, 0)?)?,
        host(&q.biases.take_axis(&ids, 0)?)?,
    );
    words.eval()?;
    let words = words.as_slice::<u32>();
    let weight = |output: usize, i: usize| {
        let at = output * k as usize + i;
        let code = f64::from(words[at / 4].to_le_bytes()[at % 4]);
        code * f64::from(scales[at / 32]) + f64::from(biases[at / 32])
    };
    report_errors(seed, "packed", [n, k], weight, |x| {
        Ok(vec![
            ("by row", by_row_sums(&q, &wide, x)?.reshape(&[PIECE, n])?),
            (
                "fixed order",
                product(Matrix::Affine(&q), x, TILE, Dtype::Float32)?,
            ),
            (
                "batched FP32",
                batched(&q, &wide, &x.as_dtype(Dtype::Float32)?)?,
            ),
            ("batched BF16", batched(&q, &wide, x)?),
        ])
    })
}

/// The BF16 build's matrix of the same shape: what a prompt runs today against FP32 operands.
fn check_dense_error(seed: &mut u64) -> Result<()> {
    let (n, k) = (19_968, 6656);
    let w = dense_noise(seed, n, k)?;
    let some = host(&w.take_axis(error_ids(n), 0)?)?;
    let weight = |output: usize, i: usize| f64::from(some[output * k as usize + i]);
    report_errors(seed, "dense", [n, k], weight, |x| {
        Ok(vec![
            (
                "fixed order",
                product(Matrix::Dense(&w), x, TILE, Dtype::Float32)?,
            ),
            ("batched FP32", dense_batched(&w, x, Dtype::Float32)?),
            ("batched BF16", dense_batched(&w, x, BF16)?),
        ])
    })
}

/// MLX's several-row dense product with both operands in `dtype`.
fn dense_batched(w: &Array, x: &Array, dtype: Dtype) -> Result<Array> {
    Ok(matmul(x.as_dtype(dtype)?, w.as_dtype(dtype)?.t())?)
}

fn report(label: &str, routes: &[Route], seconds: &[f64], rows: i32) {
    for (route, s) in routes.iter().zip(seconds) {
        println!(
            "block_gemv time {label} rows={rows} route={route:?} ms={:.4} ms_per_row={:.4} vs_first={:.3}",
            s * 1e3,
            s * 1e3 / f64::from(rows),
            s / seconds[0]
        );
    }
}

/// The first product of each shape, and every loaded weight of that shape.
fn shapes(layers: &[Vec<Weight>]) -> Vec<(usize, Vec<(&Weight, bool)>)> {
    let shape = |i: usize| (LAYER[i].1, LAYER[i].2);
    (0..LAYER.len())
        .filter(|&i| !(0..i).any(|j| shape(i) == shape(j)))
        .map(|i| {
            let same = layers
                .iter()
                .flat_map(|l| l.iter().enumerate())
                .filter(|(j, _)| shape(*j) == shape(i))
                .map(|(_, w)| (w, false))
                .collect();
            (i, same)
        })
        .collect()
}

/// Every shape on its own, then the layers in order as part of a step of [`LAYERS`] layers.
fn time_layers(
    label: &str,
    routes: &[Route],
    layers: &[Vec<Weight>],
    keep: impl Fn(&Weight) -> bool,
    x: &Array,
    samples: usize,
) -> Result<Vec<f64>> {
    let rows = x.shape()[1];
    for (i, same) in shapes(layers) {
        if keep(same[0].0) {
            let mut seconds = times(routes, &same, x, samples)?;
            seconds.iter_mut().for_each(|s| *s /= same.len() as f64);
            report(&format!("{label} {}", LAYER[i].0), routes, &seconds, rows);
        }
    }
    let all: Vec<_> = layers
        .iter()
        .flatten()
        .filter(|w| keep(w))
        .map(|w| (w, false))
        .collect();
    let mut seconds = times(routes, &all, x, samples)?;
    seconds
        .iter_mut()
        .for_each(|s| *s *= f64::from(LAYERS) / LOADED as f64);
    Ok(seconds)
}

/// Manual only. It needs about 8 GB and no files.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_block_products_against_current_routes() -> Result<()> {
    app_build::require();
    let mut seed = 0;
    let host = std::process::Command::new("/usr/sbin/sysctl")
        .args(["-n", "hw.model", "machdep.cpu.brand_string", "hw.memsize"])
        .output()?;
    println!(
        "block_gemv host {:?}",
        String::from_utf8_lossy(&host.stdout)
    );
    for build in ["mlx_q8", "bf16"] {
        let packed = build == "mlx_q8";
        mlx_rs::memory::reset_peak_memory();
        let load = |seed: &mut u64, mut shape: (&'static str, i32, i32, bool)| {
            shape.3 &= packed;
            Weight::new(seed, shape)
        };
        let layers = (0..LOADED)
            .map(|_| LAYER.iter().map(|&s| load(&mut seed, s)).collect())
            .collect::<Result<Vec<Vec<_>>>>()?;
        let head = load(&mut seed, HEAD)?;
        mlx_rs::memory::clear_cache();
        for (i, same) in shapes(&layers) {
            check_rows(LAYER[i].0, same[0].0, &mut seed)?;
            if matches!(same[0].0, Weight::Packed(..)) {
                check_piece(LAYER[i].0, same[0].0, &mut seed)?;
            }
        }
        check_rows("head", &head, &mut seed)?;

        for rows in [1, 2, 3, 4, 8] {
            let x = noise(&mut seed, [rows, 19_968], 1.)?.reshape(&[1, rows, -1])?;
            let mut routes = match packed {
                true => vec![Route::ByRow, Route::ByRowUnsynced],
                false => vec![Route::Batched(BF16), Route::ByRow],
            };
            routes.extend(step_tiles(rows).map(Route::Block));
            routes.push(Route::Links);
            let mut step = time_layers(build, &routes, &layers, |_| true, &x, SAMPLES)?;
            let head = times(&routes, &[(&head, true)], &x, SAMPLES)?;
            report(&format!("{build} head"), &routes, &head, rows);
            step.iter_mut().zip(&head).for_each(|(s, h)| *s += h);
            report(&format!("{build} step products"), &routes, &step, rows);
        }
        if packed {
            check_packed_error(&mut seed)?;
            mlx_rs::memory::clear_cache();
            for rows in [128, PIECE] {
                let x = noise(&mut seed, [rows, 19_968], 1.)?.reshape(&[1, rows, -1])?;
                let mut routes = vec![
                    Route::ByRow,
                    Route::ByRowUnsynced,
                    Route::Batched(Dtype::Float32),
                    Route::Batched(BF16),
                ];
                routes.extend(PIECE_TILES.map(Route::Block));
                routes.push(Route::Links);
                let is_packed = |w: &Weight| matches!(w, Weight::Packed(..));
                let piece = time_layers("mlx_q8 piece", &routes, &layers, is_packed, &x, 5)?;
                report("mlx_q8 piece packed products", &routes, &piece, rows);
                // A prompt already runs these two in MLX's batched kernel.
                let routes = [
                    Route::Batched(BF16),
                    Route::Block(tile(16, 4)),
                    Route::Links,
                ];
                let dense = |w: &Weight| !is_packed(w);
                let piece = time_layers("mlx_q8 piece", &routes, &layers, dense, &x, 5)?;
                report("mlx_q8 piece dense products", &routes, &piece, rows);
            }
        }
        if !packed {
            check_dense_error(&mut seed)?;
            mlx_rs::memory::clear_cache();
            for rows in [128, PIECE] {
                let x = noise(&mut seed, [rows, 19_968], 1.)?.reshape(&[1, rows, -1])?;
                let routes = [
                    Route::Batched(BF16),
                    Route::Batched(Dtype::Float32),
                    Route::Links,
                ];
                let piece = time_layers("bf16 piece", &routes, &layers, |_| true, &x, 5)?;
                report("bf16 piece products", &routes, &piece, rows);
            }
        }
        println!(
            "block_gemv memory {build}: peak {} bytes",
            mlx_rs::memory::get_peak_memory()
        );
        drop((layers, head));
        mlx_rs::memory::clear_cache();
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED block_gemv::tests::probe::glimmer_block_products_against_current_routes"
    );
    Ok(())
}
