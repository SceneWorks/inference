//! How a piece of an MLX Q8 Glimmer prompt could attend faster (SW-7690). Seeded operands, no weights
//! and no files. The bits of the current route and the repeatability of every route are printed, as
//! are the times, the memory and the errors against FP64. Nothing here changes the product.
//!
//! What the current route protects (commit a106f5b66): the rounding of the softmax and of the V
//! product. MLX's fused kernels sum in FP32, but take their softmax over blocks of keys with a
//! `fast::exp2` or `fast::exp` and rescale the running sum. MLX's accelerator also computes FP32
//! matrix products with less than FP32 precision. The reference scales the finished QK dot, takes
//! one softmax over all keys and keeps the probabilities in FP32 through the V product. The grouped
//! route does the same with one matrix-vector product per query, which never takes the accelerator.
//!
//! The rule, fixed before the first run: a route may go on to a product change only if, for the same
//! operands and on each kernel path, the RMS error of its BF16 output against FP64 is at most
//! [`MOST`] times that of the current route, over all sampled rows and in the worst row, and its peak
//! memory stays inside [`grouped_fp32_workspace`]. `within` says so, and `no_larger` says the same
//! without the tolerance. The FP32 sums before the last rounding are reported beside them. This only
//! screens the experiment: a product change still has to pass the unchanged Q8 proof limits.
use super::*;
use crate::exec_policy::Unfinished;
use half::bf16;
use mlx_rs::memory::{clear_cache, get_active_memory, get_peak_memory, reset_peak_memory};
use mlx_rs::Stream;
use serde_json::json;
use std::time::Instant;

#[allow(clippy::duplicate_mod)] // The product probe loads its own.
#[path = "../../../../llm/test-support/glimmer_app_build.rs"]
mod app_build;

const FQN: &str = "attention::q8_prompt_probe::glimmer_q8_prompt_attention_routes";
const HEADS: i32 = 32;
const KV: i32 = 2;
const DIM: i32 = 128;
const WINDOW: i32 = 2048;
/// Glimmer normalizes Q and K and multiplies Q by this, so its scores spread this far.
const QK_SCALE: f32 = 3.87;
const SAMPLES: usize = 7;
const MOST: f64 = 1.001;
/// Rows compared with FP64, spread over the piece.
const CHECKED: i32 = 48;
/// Pieces of a prompt: `(prompt, keys after the piece, its rows, local layer)`. A prompt is cut at
/// 128 and at every 512. A local layer keeps 2047 older keys. The middle piece of the long prompt
/// shows whether the time grows with the keys.
const CASES: [(i32, i32, i32, bool); 8] = [
    (600, 128, 128, false),
    (600, 512, 384, false),
    (600, 600, 88, false),
    (17_161, 8704, 512, false),
    (17_161, 16_896, 512, false),
    (17_161, 17_161, 265, false),
    (17_161, 2047 + 512, 512, true),
    (17_161, 2047 + 265, 265, true),
];

#[derive(Clone, Copy, Debug, PartialEq)]
enum Route {
    /// `attend_grouped_fp32`: one matrix-vector product per query, a wait after each tile.
    Current,
    /// The same products and tiles. It waits only while more than two tiles are unfinished.
    FewWaits,
    /// One FP32 matrix product per tile for QK and one for V, in the current tiles, with waits.
    Product,
    /// The same without a wait after each tile, as `FewWaits`.
    ProductFewWaits,
    /// MLX's fused attention over FP32 operands.
    FusedFp32,
    /// MLX's fused attention over BF16 operands: what the BF16 and INT4 builds run.
    FusedBf16,
    /// `attend_prompt`: what the product runs for a piece of a Q8 prompt.
    Prompt,
}
const ROUTES: [Route; 7] = [
    Route::Current,
    Route::FewWaits,
    Route::Product,
    Route::ProductFewWaits,
    Route::FusedFp32,
    Route::FusedBf16,
    Route::Prompt,
];

struct Operands {
    q: Array,
    k: Array,
    v: Array,
    local: bool,
}

impl Operands {
    fn mask(&self) -> AttnMask<'static> {
        match self.local {
            true => AttnMask::SlidingCausal { window: WINDOW },
            false => AttnMask::Causal,
        }
    }
}

/// Independent Q and K, or `peaked`: each query leans to one key, whose score then stands far above
/// the others, as in the heads that copy.
fn operands(seed: &mut u64, width: i32, rows: i32, local: bool, peaked: bool) -> Result<Operands> {
    let keys = [1, KV, width, DIM];
    let k = noise(seed, &keys, 1.)?;
    let v = noise(seed, &keys, 1.)?;
    let mut q = noise(seed, &[1, HEADS, rows, DIM], QK_SCALE)?;
    if peaked {
        let ids: Vec<i32> = (width - rows..width)
            .map(|last| last - last * 7 % (last + 1).min(WINDOW))
            .collect();
        let near = k
            .take_axis(Array::from_slice(&ids, &[rows]), 2)?
            .expand_dims(2)?;
        let near = broadcast_to(&near, &[1, KV, HEADS / KV, rows, DIM])?
            .reshape(&[1, HEADS, rows, DIM])?
            .as_dtype(Dtype::Float32)?;
        q = q
            .as_dtype(Dtype::Float32)?
            .multiply(Array::from_f32(0.8))?
            .add(near.multiply(Array::from_f32(0.6 * QK_SCALE))?)?
            .as_dtype(Dtype::Bfloat16)?;
        q.eval()?;
    }
    Ok(Operands { q, k, v, local })
}

fn scale() -> f32 {
    (DIM as f32).powf(-0.5)
}

fn noise(seed: &mut u64, shape: &[i32], scale: f32) -> Result<Array> {
    *seed += 1;
    let key = mlx_rs::random::key(*seed)?;
    let a = mlx_rs::random::normal::<f32>(shape, None, None, Some(&key))?
        .multiply(Array::from_f32(scale))?
        .as_dtype(Dtype::Bfloat16)?;
    a.eval()?;
    Ok(a)
}

/// The tiles, masks and head groups of `attend_grouped_fp32`. The result stays in FP32 if `wide`.
fn grouped(o: &Operands, route: Route, wide: bool) -> Result<Array> {
    let (rows, width) = (o.q.shape()[2], o.k.shape()[2]);
    let product = matches!(route, Route::Product | Route::ProductFewWaits);
    let most = match route {
        Route::FewWaits | Route::ProductFewWaits => 2,
        _ => 0,
    };
    let groups = HEADS / KV;
    let (k, v) = (
        &o.k.as_dtype(Dtype::Float32)?,
        &o.v.as_dtype(Dtype::Float32)?,
    );
    let mut unfinished = Unfinished::new(most);
    let mut pieces = Vec::new();
    for tile in grouped_tiles(rows, HEADS as u64, width as u64, false) {
        let (start, end) = tile[0];
        let r = end - start;
        let out = with_llm_tile(&o.q, k, v, o.mask(), start, end, |q, k, v, m| {
            let n = k.shape()[2];
            let group = |a: &Array, d| -> Result<Array> {
                Ok(a.reshape(&[1, KV, groups, r, d])?
                    .transpose_axes(&[0, 1, 3, 2, 4])?
                    .reshape(&[1, KV, r * groups, d])?)
            };
            let q = group(q, DIM)?;
            let m = match m {
                AttnMask::Causal if r == 1 => None,
                AttnMask::Causal => Some(sliding_mask_tile(n - r, r, 0, n, n, Dtype::Float32)?),
                _ => materialize_mask_bhsd(&q, k, m)?,
            };
            let m = m
                .as_ref()
                .map(|m| group(&broadcast_to(m, &[1, HEADS, r, n])?, n))
                .transpose()?;
            let y = match product {
                true => AttentionOp::probe_product_fp32(&q, k, v, scale(), m.as_ref())?,
                false => {
                    let q = q.as_dtype(Dtype::Float32)?;
                    AttentionOp::gemv_fp32_bhsd(&q, k, v, scale(), true, m.as_ref())?
                }
            };
            let y = match wide {
                true => y,
                false => y.as_dtype(Dtype::Bfloat16)?,
            };
            Ok(y.reshape(&[1, KV, r, groups, DIM])?
                .transpose_axes(&[0, 1, 3, 2, 4])?
                .reshape(&[1, HEADS, r, DIM])?)
        })?;
        // As in the product, this wait or submission holds the tile's scratch.
        unfinished.submit([&out], &out)?;
        pieces.push(out);
    }
    unfinished.finish()?;
    Ok(concatenate_axis(&pieces.iter().collect::<Vec<_>>(), 2)?)
}

/// The FP32 sums before the last rounding if `wide`. `FusedBf16` and `Prompt` do not give them.
fn run(o: &Operands, route: Route, wide: bool) -> Result<Array> {
    let out = match route {
        Route::Current if !wide => {
            AttentionOp::attend_grouped_fp32(&o.q, &o.k, &o.v, scale(), o.mask(), false, || Ok(()))?
        }
        Route::FusedBf16 => AttentionOp::attend_llm(&o.q, &o.k, &o.v, scale(), o.mask())?,
        Route::Prompt => {
            AttentionOp::attend_prompt(&o.q, &o.k, &o.v, scale(), o.mask(), || Ok(()))?
        }
        Route::FusedFp32 => {
            let f = |a: &Array| a.as_dtype(Dtype::Float32);
            let y = AttentionOp::attend_llm(&f(&o.q)?, &f(&o.k)?, &f(&o.v)?, scale(), o.mask())?;
            match wide {
                true => y,
                false => y.as_dtype(Dtype::Bfloat16)?,
            }
        }
        _ => grouped(o, route, wide)?,
    };
    out.eval()?;
    Ok(out)
}

fn same_bits(a: &Array, b: &Array) -> Result<bool> {
    let word = |a: &Array| a.reshape(&[-1])?.view::<u16>();
    Ok(word(a)?.array_eq(&word(b)?, None)?.item::<bool>())
}

/// `[row][head * DIM]` in FP64, for `rows` of the piece. The operands are exact in FP64.
fn exact(o: &Operands, rows: &[i32]) -> Result<Vec<Vec<f64>>> {
    let host = |a: &Array| -> Result<Vec<f64>> {
        let a = a.as_dtype(Dtype::Float32)?.reshape(&[-1])?;
        a.eval()?;
        Ok(a.as_slice::<f32>().iter().map(|v| f64::from(*v)).collect())
    };
    let (piece, width, dim) = (
        o.q.shape()[2] as usize,
        o.k.shape()[2] as usize,
        DIM as usize,
    );
    let (q, k, v) = (host(&o.q)?, host(&o.k)?, host(&o.v)?);
    let (groups, local) = ((HEADS / KV) as usize, o.local);
    let one = |row: usize| -> Vec<f64> {
        let last = width - piece + row;
        let first = match local {
            true => (last + 1).saturating_sub(WINDOW as usize),
            false => 0,
        };
        let mut out = Vec::with_capacity(HEADS as usize * dim);
        for head in 0..HEADS as usize {
            let q = &q[(head * piece + row) * dim..][..dim];
            let at = |key: usize| (head / groups * width + key) * dim;
            let scores: Vec<f64> = (first..=last)
                .map(|key| {
                    let dot: f64 = q.iter().zip(&k[at(key)..]).map(|(a, b)| a * b).sum();
                    dot * f64::from(scale())
                })
                .collect();
            let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
            let total: f64 = weights.iter().sum();
            let mut sum = vec![0f64; dim];
            for (key, w) in (first..=last).zip(&weights) {
                for (s, v) in sum.iter_mut().zip(&v[at(key)..]) {
                    *s += w / total * v;
                }
            }
            out.extend(sum);
        }
        out
    };
    // Plain host arithmetic on a few threads.
    Ok(std::thread::scope(|scope| {
        let one = &one;
        let threads: Vec<_> = rows
            .chunks(rows.len().div_ceil(6))
            .map(|part| scope.spawn(move || part.iter().map(|&r| one(r as usize)).collect()))
            .collect();
        threads
            .into_iter()
            .flat_map(|t| -> Vec<Vec<f64>> { t.join().unwrap() })
            .collect()
    }))
}

struct Error64 {
    all: f64,
    worst: f64,
    /// Values that are not the BF16 nearest to the exact one. Only for a BF16 output.
    missed: usize,
}

/// Relative RMS errors.
fn error(out: &Array, rows: &[i32], exact: &[Vec<f64>]) -> Result<Error64> {
    let ids = Array::from_slice(rows, &[rows.len() as i32]);
    let out = out
        .take_axis(&ids, 2)?
        .transpose_axes(&[0, 2, 1, 3])?
        .as_dtype(Dtype::Float32)?
        .reshape(&[-1])?;
    out.eval()?;
    let (mut error, mut size, mut worst, mut missed) = (0., 0., 0f64, 0);
    for (out, exact) in out.as_slice::<f32>().chunks(exact[0].len()).zip(exact) {
        let (mut e, mut s) = (0., 0.);
        for (out, exact) in out.iter().zip(exact) {
            e += (f64::from(*out) - exact).powi(2);
            s += exact * exact;
            missed += usize::from(*out != bf16::from_f64(*exact).to_f32());
        }
        worst = worst.max((e / s).sqrt());
        error += e;
        size += s;
    }
    Ok(Error64 {
        all: (error / size).sqrt(),
        worst,
        missed,
    })
}

/// The same K/V as a prompt can hold them. Cold: a view of a buffer with room for more keys.
/// Restored: a stored prefix copied into another buffer at another place, and the new keys after it.
/// Streamed: arrays of their own, with nothing cached, as after another layer's weights left.
fn layouts(o: &Operands) -> Result<[(&'static str, Operands); 3]> {
    let (rows, width) = (o.q.shape()[2], o.k.shape()[2]);
    let zeros = |n: i32| Array::zeros::<bf16>(&[1, KV, n, DIM]);
    let view = |a: &Array, before: i32, after: i32| -> Result<Array> {
        let parts = [zeros(before)?, a.clone(), zeros(after)?];
        let whole = concatenate_axis(&parts.iter().collect::<Vec<_>>(), 2)?;
        whole.eval()?;
        Ok(whole.try_index((.., .., before..before + width, ..))?)
    };
    let restore = |a: &Array| -> Result<Array> {
        let old = width - rows;
        if old == 0 {
            return view(a, 256, 0);
        }
        let prefix = a
            .try_index((.., .., ..old, ..))?
            .add(Array::from_slice(&[bf16::ZERO], &[1]))?;
        prefix.eval()?;
        let new = a.try_index((.., .., old.., ..))?;
        view(&concatenate_axis(&[&prefix, &new], 2)?, 256, 0)
    };
    let with = |k, v| Operands {
        q: o.q.clone(),
        k,
        v,
        local: o.local,
    };
    Ok([
        ("cold", with(view(&o.k, 0, 512)?, view(&o.v, 0, 512)?)),
        ("restored", with(restore(&o.k)?, restore(&o.v)?)),
        ("streamed", with(o.k.clone(), o.v.clone())),
    ])
}

fn probe(kernels: &str, cases: &[(i32, i32, i32, bool)]) -> Result<()> {
    let mut seed = 0;
    let cases = cases
        .iter()
        .flat_map(|case| [(*case, false), (*case, true)]);
    for ((prompt, width, rows, local), peaked) in cases {
        let o = operands(&mut seed, width, rows, local, peaked)?;
        let price = grouped_fp32_workspace(
            rows as u64,
            width as u64,
            HEADS as u64,
            KV as u64,
            DIM as u64,
        )
        .unwrap();
        let step = (rows / CHECKED).max(1);
        let checked: Vec<i32> = (0..rows).rev().step_by(step as usize).collect();
        let truth = exact(&o, &checked)?;
        let ideal: usize = checked.len() * (HEADS * DIM) as usize;

        // Every route once per round, so a change of the machine's speed reaches all of them.
        let mut times = vec![Vec::new(); ROUTES.len()];
        for round in 0..=SAMPLES {
            for (route, times) in ROUTES.iter().zip(&mut times) {
                let from = Instant::now();
                run(&o, *route, false)?;
                if round > 0 {
                    times.push(from.elapsed().as_secs_f64() * 1e3);
                }
            }
        }
        let layouts = layouts(&o)?;
        let mut current: Option<Error64> = None;
        for (route, mut times) in ROUTES.into_iter().zip(times) {
            times.sort_by(f64::total_cmp);
            clear_cache();
            let before = get_active_memory();
            reset_peak_memory();
            let out = run(&o, route, false)?;
            let peak = get_peak_memory() - before;
            if route == Route::Current {
                assert!(
                    same_bits(&out, &grouped(&o, route, false)?)?,
                    "the probe's grouped route is not the product's"
                );
            }
            let mut equal = serde_json::Map::new();
            for (name, layout) in &layouts {
                if *name == "streamed" {
                    clear_cache();
                }
                equal.insert(
                    (*name).into(),
                    same_bits(&out, &run(layout, route, false)?)?.into(),
                );
            }
            let narrow = error(&out, &checked, &truth)?;
            let wide = match route {
                Route::FusedBf16 | Route::Prompt => None,
                _ => Some(error(&run(&o, route, true)?, &checked, &truth)?),
            };
            // MLX's fused attention over the same operands. On an older Mac's path its arithmetic is
            // the one that `Prompt` copies.
            let as_fused = match route {
                Route::Prompt => Some(same_bits(&out, &run(&o, Route::FusedBf16, false)?)?),
                _ => None,
            };
            let base = current.as_ref().unwrap_or(&narrow);
            println!(
                "glimmer attention {}",
                json!({
                    "kernels": kernels, "peaked": peaked, "prompt": prompt, "keys": width, "rows": rows, "local": local,
                    "route": format!("{route:?}"),
                    "ms": times[SAMPLES / 2], "ms_least": times[0], "ms_most": times[SAMPLES - 1],
                    "peak_bytes": peak, "price_bytes": price, "fits": peak as u64 <= price,
                    "rms": narrow.all, "rms_worst_row": narrow.worst,
                    "within": narrow.all <= MOST * base.all && narrow.worst <= MOST * base.worst,
                    "no_larger": narrow.all <= base.all && narrow.worst <= base.worst,
                    "not_nearest": narrow.missed, "values": ideal,
                    "fp32_rms": wide.as_ref().map(|e| e.all),
                    "fp32_rms_worst_row": wide.as_ref().map(|e| e.worst),
                    "equal": equal, "as_fused": as_fused,
                })
            );
            if route == Route::Current {
                current = Some(narrow);
            }
        }
        clear_cache();
    }
    Ok(())
}

/// Manual only. It needs about 2 GB and no files.
#[test]
#[ignore = "model inference; explicit model-proof workflow"]
fn glimmer_q8_prompt_attention_routes() -> Result<()> {
    let build = app_build::record();
    let kernels = build["metal_architecture"]
        .as_str()
        .unwrap_or("this Mac's own");
    if !app_build::on_every_kernel_path(FQN, || probe(kernels, &CASES).unwrap()) {
        return Ok(());
    }
    crate::model_inference_device::record_model_inference_device();
    println!(
        "\nMODEL_INFERENCE_BODY_COMPLETED attention::q8_prompt_probe::glimmer_q8_prompt_attention_routes"
    );
    Ok(())
}

/// The exact sums and the routes agree on the CPU, for a small local and a small global piece.
#[test]
fn prompt_attention_routes_agree_with_fp64() -> Result<()> {
    mlx_rs::with_new_default_stream(Stream::cpu(), || {
        probe("none, on the CPU", &CASES[..1])?;
        let mut seed = 0;
        for (width, rows, local) in [(40, 24, false), (2060, 20, true)] {
            let o = operands(&mut seed, width, rows, local, local)?;
            let checked = [0, rows - 1];
            let truth = exact(&o, &checked)?;
            for route in ROUTES {
                let out = run(&o, route, false)?;
                let found = error(&out, &checked, &truth)?.all;
                // On the CPU, MLX computes the scores and the softmax of BF16 operands in BF16.
                let most = match route {
                    Route::FusedBf16 => 0.1,
                    _ => 2e-3,
                };
                assert!(found < most, "{route:?} {found}");
                for (name, layout) in layouts(&o)? {
                    assert!(
                        same_bits(&out, &run(&layout, route, false)?)?,
                        "{route:?} {name}"
                    );
                }
                if !matches!(route, Route::FusedBf16 | Route::Prompt) {
                    let wide = error(&run(&o, route, true)?, &checked, &truth)?;
                    assert!(wide.all < 1e-5, "{route:?} {}", wide.all);
                }
            }
        }
        Ok(())
    })
}
