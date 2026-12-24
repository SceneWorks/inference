//! Fixed-order products against the current routes, at Glimmer's shapes with seeded weights. The
//! bits are asserted. The times are printed for a decision and have no limit here.
use super::*;
use crate::glimmer_q8::{decoder_projection, each_row};
use crate::Projection;
use mlx_rs::ops::{indexing::TryIndexOp, matmul, quantized_matmul};
use std::time::Instant;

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

enum Weight {
    Dense(Array),
    /// The matrix, and its scales and biases in FP32 for [`Route::Unsynced`].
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
        }
    }

    fn bytes(&self) -> usize {
        match self.matrix() {
            Matrix::Dense(w) => w.nbytes(),
            Matrix::Affine(q) => q.weight.nbytes() + q.scales.nbytes() + q.biases.nbytes(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    /// What a step runs today: one call of MLX's kernel for a BF16 product, and for the Q8 build
    /// the route that repeats one-row bits.
    Current,
    /// The Q8 build's packed product without its wait after each product and with FP32 scales
    /// prepared once.
    Unsynced,
    /// The fixed-order kernel with this many outputs to a SIMD group.
    Block(i32),
    /// No product: the operations that chain two products.
    Links,
}

fn run(route: Route, weight: &Weight, head: bool, x: &Array) -> Result<Array> {
    Ok(match (route, weight) {
        (Route::Links, _) => x.clone(),
        (Route::Block(outputs), _) => product(weight.matrix(), x, outputs)?,
        (_, Weight::Dense(w)) if x.shape()[1] == 1 => matmul(x, w.t())?,
        // The BF16 build's batched kernel, and by row in the Q8 build.
        (Route::Current, Weight::Dense(w)) => matmul(x, w.t())?,
        (Route::Unsynced, Weight::Dense(w)) => {
            each_row(x, |_, x| matmul(x, w.t()).map_err(Error::from))?
        }
        (Route::Current, Weight::Packed(p, _)) if head => each_row(x, |_, x| p.forward(x))?,
        (Route::Current, Weight::Packed(p, _)) => decoder_projection(p, x, true)?,
        (Route::Unsynced, Weight::Packed(p, _)) if head => each_row(x, |_, x| p.forward(x))?,
        (Route::Unsynced, Weight::Packed(Projection::Quantized(q), [scales, biases])) => {
            let [b, s, k] = *x.shape() else {
                unreachable!()
            };
            quantized_matmul(
                x.reshape(&[-1, 1, k])?.as_dtype(Dtype::Float32)?,
                q.weight.expand_dims(0)?,
                scales,
                Some(biases),
                true,
                GROUP_SIZE,
                8,
            )?
            .as_dtype(Dtype::Bfloat16)?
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
fn times(routes: &[Route], weights: &[(&Weight, bool)], x: &Array) -> Result<Vec<f64>> {
    let bytes: usize = weights.iter().map(|(w, _)| w.bytes()).sum();
    let passes = (1usize << 30).div_ceil(bytes).min(32);
    let mut samples = vec![Vec::new(); routes.len()];
    for sample in 0..=SAMPLES {
        for (route, samples) in routes.iter().zip(&mut samples) {
            let seconds = chain(*route, weights, passes, x)? / passes as f64;
            // The first turn compiles the kernels.
            if sample > 0 {
                samples.push(seconds);
            }
        }
    }
    Ok(samples
        .into_iter()
        .map(|mut s| {
            s.sort_by(f64::total_cmp);
            s[SAMPLES / 2]
        })
        .collect())
}

/// A row keeps the bits it has alone at every position of one to eight rows, whatever the other
/// rows hold, and for every number of outputs in a SIMD group.
fn check_rows(name: &str, weight: &Weight, seed: &mut u64) -> Result<()> {
    let k = weight.width();
    let word = |a: &Array| a.view::<u16>().map_err(Error::from);
    let one = row_noise(seed, 1, k)?;
    let lone = product(weight.matrix(), &one, OUTPUTS)?;
    lone.eval()?;
    let other = row_noise(seed, MAX_ROWS, k)?;
    let fill = |v: f32| {
        Array::from_slice(
            &vec![bf16::from_f32(v); (MAX_ROWS * k) as usize],
            &[MAX_ROWS, k],
        )
    };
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
    for rows in 1..=MAX_ROWS {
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
                for outputs in [4, 8, 16].into_iter().filter(|o| o * rows <= 64) {
                    let y = product(weight.matrix(), &x, outputs)?;
                    let y = y.take_axis(Array::from_slice(&[at], &[1]), 0)?;
                    let same = word(&y)?.array_eq(&word(&lone)?, None)?;
                    assert!(
                        same.item::<bool>(),
                        "{name}: row {at} of {rows} with {kind}, {outputs} outputs"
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
    };
    assert!(expected.iter().any(|v| v & 0x7fff != 0), "{name}: all zero");
    let actual = lone.take_axis(&ids, 1)?.reshape(&[-1])?;
    assert_eq!(bits(&actual)?, expected, "{name}: reference");
    let plain = noise(seed, [1, k], 1.)?;
    let block = product(weight.matrix(), &plain, OUTPUTS)?;
    let current = run(
        Route::Current,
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

fn report(label: &str, routes: &[Route], seconds: &[f64], rows: i32) {
    for (route, s) in routes.iter().zip(seconds) {
        println!(
            "block_gemv time {label} rows={rows} route={route:?} ms={:.4} ms_per_row={:.4} vs_current={:.3}",
            s * 1e3,
            s * 1e3 / f64::from(rows),
            s / seconds[0]
        );
    }
}

/// Manual only. It needs about 8 GB and no files.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_block_products_against_current_routes() -> Result<()> {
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
        let load = |seed: &mut u64, mut shape: (&'static str, i32, i32, bool)| {
            shape.3 &= packed;
            Weight::new(seed, shape)
        };
        let layers = (0..LOADED)
            .map(|_| LAYER.iter().map(|&s| load(&mut seed, s)).collect())
            .collect::<Result<Vec<Vec<_>>>>()?;
        let head = load(&mut seed, HEAD)?;
        mlx_rs::memory::clear_cache();
        for (i, (name, ..)) in LAYER.iter().enumerate() {
            // v, gate and up have the shapes of k, q and mlp gate.
            if !["v", "gate", "up"].contains(name) {
                check_rows(name, &layers[0][i], &mut seed)?;
            }
        }
        check_rows("head", &head, &mut seed)?;

        for rows in [1, 2, 4, 8] {
            let x = noise(&mut seed, [rows, 19_968], 1.)?.reshape(&[1, rows, -1])?;
            let mut routes = vec![Route::Current];
            if packed {
                routes.push(Route::Unsynced);
            }
            routes.extend(
                [4, 8, 16]
                    .into_iter()
                    .filter(|o| o * rows <= 64)
                    .map(Route::Block),
            );
            routes.push(Route::Links);
            for (i, (name, ..)) in LAYER.iter().enumerate() {
                if ["v", "gate", "up"].contains(name) {
                    continue;
                }
                let shape = LAYER[i];
                let same = layers
                    .iter()
                    .flat_map(|l| l.iter().zip(&LAYER))
                    .filter(|(_, s)| (s.1, s.2) == (shape.1, shape.2))
                    .map(|(w, _)| (w, false))
                    .collect::<Vec<_>>();
                let seconds: Vec<f64> = times(&routes, &same, &x)?
                    .into_iter()
                    .map(|s| s / same.len() as f64)
                    .collect();
                report(&format!("{build} {name}"), &routes, &seconds, rows);
            }
            let head_time = times(&routes, &[(&head, true)], &x)?;
            report(&format!("{build} head"), &routes, &head_time, rows);
            let all = layers
                .iter()
                .flatten()
                .map(|w| (w, false))
                .collect::<Vec<_>>();
            let step: Vec<f64> = times(&routes, &all, &x)?
                .into_iter()
                .zip(&head_time)
                .map(|(layers, head)| layers * f64::from(LAYERS) / LOADED as f64 + head)
                .collect();
            report(&format!("{build} step products"), &routes, &step, rows);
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
