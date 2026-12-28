//! Glimmer's CUDA attention on seeded operands, compared with FP64 sums.
//!
//! The W4A8 step check compares attention with FP64 too, but its bound adds up the worst case of
//! every rounding. At 17,000 keys that is too wide to refuse BF16 partial sums. This limit follows
//! from the expected size of the roundings and refuses them. It changes no rule of the step check.
use super::*;
use candle_layers::attention::AttentionOp;
use half::bf16;

const HEADS: usize = 32;
const KV_HEADS: usize = 2;
const DIM: usize = 128;
/// The first global layer.
const GLOBAL: usize = 3;
/// The keys of one partial result of the kernel for single rows (`DECODE_ATTN_CHUNK`).
const CHUNK: usize = 64;

/// The rows of a verified block of drafted tokens. They fill one launch of the kernel.
const VERIFIED: usize = GLIMMER_ATTENTION_ROWS;
/// The columns of a wrapped ring that are stored before its first one, no multiple of a chunk.
const WRAPPED: usize = 700;

/// Fixed-seed standard normal values (SplitMix64 and Box-Muller).
struct Normal(u64);

impl Normal {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }

    fn tensor(&mut self, heads: usize, rows: usize, device: &Device) -> Result<Tensor> {
        let values = (0..heads * rows * DIM).map(|_| {
            let radius = (-2. * (1. - self.uniform()).ln()).sqrt();
            bf16::from_f64(radius * (std::f64::consts::TAU * self.uniform()).cos())
        });
        let values: Vec<_> = values.collect();
        Ok(Tensor::from_vec(values, (1, heads, rows, DIM), device)?)
    }
}

fn host(t: &Tensor) -> Result<Vec<f64>> {
    let values = t.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
    Ok(values.into_iter().map(f64::from).collect())
}

fn narrow(x: f64) -> f64 {
    bf16::from_f64(x).to_f64()
}

/// One row of one head: its FP64 attention, how far FP32 sums may be from it, and the results of two
/// less precise versions.
struct Row {
    head: usize,
    row: usize,
    exact: [f64; DIM],
    limit: [f64; DIM],
    /// The sum of `weight * V` of every part of the keys rounded to BF16.
    partial_sums: [f64; DIM],
    /// The normalized weights rounded to BF16.
    weights: [f64; DIM],
}

/// Three rows of every head. `part` keys go into one partial result of the route.
///
/// The limit follows from the arithmetic and the operands. It was written before any CUDA run, and no
/// measured error is in it. One FP32 rounding of `x` is taken as an independent error, uniform in
/// `u|x|` with `u = 2^-24`, so its variance is `(ux)^2 / 3`. With `w` for a key's weight relative to
/// the peak, `W` for their sum and `y` for the result, the variances of a value add up as follows:
///
/// 1. A score is a sum of 128 products, which are exact, because BF16 has 8 significant bits. Its
///    partial sums `p` give it the variance `u^2/3 * scale^2 * sum(p^2)`, and the scaling at most
///    `(2us)^2`. The subtraction of the peak gives `(u(s - peak))^2 / 3`. For `expf` 4 units in the
///    last place, `8u`, are assumed. NVIDIA documents 1 or 2. An error `e` of a score moves the
///    result by `w e (v - y) / W`. The random V do not depend on the scores, so these errors add as
///    independent ones.
/// 2. The prompt route divides each weight by `W` and rounds its product with V. Each rounding moves
///    the result by at most `u w v / W`.
/// 3. The sum of `w v` and that of `w` are rounded after each key: `u^2/3 * sum(S^2) / W^2` over the
///    partial sums `S`. For random operands that is about `keys / 6 * (uy)^2`, and it dominates long
///    contexts.
/// 4. The kernel for single rows gives each chunk of 64 keys its own peak, and the packed prompt route
///    each tile of 2,048. Combining a part takes one more `expf`, of at most `8u`. A chunk each is
///    counted for both.
/// 5. The last division is rounded once.
///
/// Step 3 adds the keys one after another. The kernel adds in slices and chunks, and cuBLAS does not
/// document its order. For random operands such orders have shorter chains with smaller partial sums,
/// so this one is the largest. cuBLAS products with less than FP32 precision, such as TF32, are far
/// beyond the limit.
///
/// The limit is 6 standard deviations. For these operands that is about 1e-5 of a row's RMS at 2,048
/// keys and 2.5e-5 at 17,161.
fn fp64_rows(
    [q, k, v]: &[Vec<f64>; 3],
    scale: f64,
    window: Option<usize>,
    part: usize,
) -> Vec<Row> {
    const U: f64 = 1. / (1u32 << 24) as f64;
    const THIRD: f64 = U * U / 3.;
    const EXP: f64 = 64. * THIRD;
    let rows = q.len() / (HEADS * DIM);
    let keys = k.len() / (KV_HEADS * DIM);
    let checked: std::collections::BTreeSet<_> = [0, rows / 3, rows - 1].into();
    let mut found = Vec::new();
    for head in 0..HEADS {
        let group = head / (HEADS / KV_HEADS) * keys * DIM;
        for &row in &checked {
            let q = &q[(head * rows + row) * DIM..][..DIM];
            let end = keys - rows + row + 1;
            let first = window.map_or(0, |w| end.saturating_sub(w));
            let held = |t: &'_ [f64]| t[group + first * DIM..group + end * DIM].to_vec();
            let (k, v) = (held(k), held(v));
            // Each score and the variance of its sum.
            let scores: Vec<(f64, f64)> = k
                .chunks_exact(DIM)
                .map(|k| {
                    let (mut p, mut squares) = (0., 0.);
                    for (a, b) in q.iter().zip(k) {
                        p += a * b;
                        squares += p * p;
                    }
                    let s = p * scale;
                    (s, THIRD * scale * scale * squares + (2. * U * s).powi(2))
                })
                .collect();
            let top = scores.iter().map(|s| s.0).fold(f64::NEG_INFINITY, f64::max);
            let total: f64 = scores.iter().map(|s| (s.0 - top).exp()).sum();
            let (mut mass, mut masses, mut errors) = (0., 0., 0.);
            let [mut sum, mut sums, mut linear, mut square] = [[0f64; DIM]; 4];
            let [mut products, mut partial_sums, mut weights] = [[0f64; DIM]; 3];
            // The mass and sum of each chunk, and the sum of each part.
            let mut chunks = vec![(0f64, [0f64; DIM]); (end - first).div_ceil(CHUNK) + 1];
            let mut parts = [0f64; DIM];
            for (i, ((s, variance), v)) in scores.iter().zip(v.chunks_exact(DIM)).enumerate() {
                let at = first + i;
                let w = (s - top).exp();
                let e = w * w * (variance + EXP + THIRD * (s - top) * (s - top));
                let coarse = narrow(w / total);
                let chunk = &mut chunks[at / CHUNK - first / CHUNK];
                chunk.0 += w;
                mass += w;
                masses += mass * mass;
                errors += e;
                for j in 0..DIM {
                    let x = w * v[j];
                    sum[j] += x;
                    sums[j] += sum[j] * sum[j];
                    linear[j] += e * v[j];
                    square[j] += e * v[j] * v[j];
                    products[j] += x * x;
                    chunk.1[j] += x;
                    parts[j] += x;
                    weights[j] += coarse * v[j];
                }
                if (at + 1).is_multiple_of(part) || at + 1 == end {
                    for j in 0..DIM {
                        partial_sums[j] += narrow(std::mem::take(&mut parts[j]));
                    }
                }
            }
            let exact = sum.map(|s| s / mass);
            let limit = std::array::from_fn(|j| {
                let y = exact[j];
                let scores = square[j] - 2. * y * linear[j] + y * y * errors;
                let combined: f64 = chunks.iter().map(|(m, s)| (s[j] - y * m).powi(2)).sum();
                let rounded = 2. * products[j] + sums[j] + y * y * masses;
                let total = scores + EXP * combined + THIRD * rounded;
                6. * (total / (mass * mass) + THIRD * y * y).sqrt()
            });
            found.push(Row {
                head,
                row,
                exact,
                limit,
                partial_sums: partial_sums.map(|s| narrow(s / mass)),
                weights: weights.map(narrow),
            });
        }
    }
    found
}

/// How far a BF16 value is from the FP64 one beyond what one rounding to BF16 explains. The FP64
/// values that round to a BF16 value reach halfway to its two neighbours.
fn beyond(value: f64, exact: f64) -> f64 {
    let bits = bf16::from_f64(value).to_bits();
    let half = |bits: u16| (bf16::from_bits(bits).to_f64() - value).abs() / 2.;
    let edge = match (exact.abs() < value.abs(), bits & 0x7fff) {
        (_, 0) => half(1),
        (true, _) => half(bits - 1),
        (false, _) => half(bits + 1),
    };
    (exact - value).abs() - edge
}

/// The largest distance of the values that `of` selects, in units of the limit.
fn worst<'a>(rows: &'a [Row], of: impl Fn(&'a Row) -> &'a [f64]) -> f64 {
    let ratios = rows.iter().flat_map(|r| {
        let values = of(r).iter().zip(r.exact).zip(r.limit);
        values.map(|((value, exact), limit)| beyond(*value, exact) / limit)
    });
    // A maximum skips NaN, so a NaN counts as infinitely far.
    let ratios = ratios.map(|x| if x.is_nan() { f64::INFINITY } else { x });
    ratios.fold(f64::NEG_INFINITY, f64::max)
}

/// Every attention route of the W4A8 modes at `base` earlier keys: a prompt piece of `rows` rows, a
/// verified block of drafted rows and a single row, over BF16 K/V and over packed Q4 K/V, and all of
/// them over the BF16 K/V of a local layer, in order and in a ring that wraps.
///
/// `peak` multiplies the queries, and with them every score. At 8 a few keys carry most of the weight.
/// The limit is not changed for that: it already follows from the scores.
fn compare(device: &Device, base: usize, rows: usize, peak: f64) -> Result<()> {
    let layer = recorder_layer([HEADS, KV_HEADS, DIM, 64, 96], &Calls::default())?;
    let Attention::Gqa(mut a) = layer.attn else {
        unreachable!("a grouped-query layer")
    };
    a.scale = (DIM as f32).sqrt().recip();
    let mut normal = Normal(7687);
    for (rows, prompt) in [(rows, true), (VERIFIED, false), (1, false)] {
        let keys = base + rows;
        let q = (normal.tensor(HEADS, rows, device)? * peak)?;
        let (k, v) = (
            normal.tensor(KV_HEADS, keys, device)?,
            normal.tensor(KV_HEADS, keys, device)?,
        );
        let starts = glimmer_attention_starts(base, rows, device)?;
        let check = |name: &str, window: Option<usize>, kv: [&Tensor; 2], out: Tensor| {
            let part = if prompt { PROMPT_KV_TILE } else { CHUNK };
            let operands = [host(&q)?, host(kv[0])?, host(kv[1])?];
            let exact = fp64_rows(&operands, f64::from(a.scale), window, part);
            assert_eq!((out.dims(), out.dtype()), (q.dims(), DType::BF16));
            let out = host(&out)?;
            let native = worst(&exact, |r| &out[(r.head * rows + r.row) * DIM..][..DIM]);
            let sums = worst(&exact, |r| &r.partial_sums);
            let weights = worst(&exact, |r| &r.weights);
            println!(
                "GLIMMER_FP64_ATTENTION {name}, {rows} rows of {keys} keys, peak {peak}: beyond FP64 {native:.3} \
                 of the limit, BF16 partial sums {sums:.1}, BF16 weights {weights:.1}"
            );
            assert!(
                native <= 1.,
                "{name}, {rows} rows of {keys} keys, peak {peak}: {native}"
            );
            assert!(sums > 1., "{name}: BF16 partial sums pass: {sums}");
            assert!(weights > 1., "{name}: BF16 weights pass: {weights}");
            Result::Ok(())
        };
        // Local layers keep BF16 K/V in both modes.
        let mode = GlimmerMode::Int4 {
            activation: glimmer::int4::Execution::W4A8,
            kv: GlimmerKv::Bf16,
        };
        for window in [None, Some(glimmer::SLIDING_WINDOW)] {
            // A local layer keeps its window and the rows of one piece.
            let kept = window.map_or(keys, |w| keys.min(w - 1 + rows));
            let part = |t: &Tensor| t.narrow(2, keys - kept, kept)?.contiguous();
            let (k, v) = (part(&k)?, part(&v)?);
            a.sliding_window = window.map(|w| w as i32);
            let out = if prompt {
                let _prefill = crate::primitives::prefill_scope(true);
                let causal = MaskNarrowing::Causal;
                a.attend_glimmer_dense(&q, &k, &v, AttnMask::Causal, causal, mode)
            } else {
                a.attend_glimmer_fixed(&q, &StoredKv::whole(&k, &v)?, base, &starts, None)
            };
            let out = __model_proof_output!(out)?;
            let name = if window.is_some() {
                "local BF16 K/V"
            } else {
                "BF16 K/V"
            };
            check(name, window, [&k, &v], out)?;
            if window.is_some() && !prompt {
                // The ring of a local layer: its last columns are stored before its first ones.
                let wrap = |t: &Tensor| {
                    let (first, last) = (
                        t.narrow(2, 0, WRAPPED)?,
                        t.narrow(2, WRAPPED, kept - WRAPPED)?,
                    );
                    Tensor::cat(&[last, first], 2)?.contiguous()
                };
                let ring = StoredKv {
                    keys: wrap(&k)?,
                    values: wrap(&v)?,
                    held: HeldColumns {
                        at: kept - WRAPPED,
                        len: kept,
                    },
                };
                let out = a.attend_glimmer_fixed(&q, &ring, base, &starts, None)?;
                check("wrapped local BF16 K/V", window, [&k, &v], out)?;
            }
        }
        a.sliding_window = None;
        let (config, mut layout) = crate::primitives::step_kv_cache::glimmer_int4_fixture();
        for layer in layout.layers.iter_mut().flatten() {
            layer.device = device.clone();
        }
        let mut cache = StepKvCache::glimmer_int4_growing(config, &layout)?;
        let kv = cache.append_glimmer_global(GLOBAL, &k, &v)?;
        let out = if prompt {
            // As the layer's own prompt forward calls it.
            AttentionOp::attend_llm_gqa_tiled(
                &q,
                KV_HEADS,
                kv.positions(),
                a.scale,
                AttnMask::Causal,
                (GLIMMER_BLOCK, PROMPT_KV_TILE),
                |range| Ok(kv.decode_tile(range)?),
            )?
        } else {
            a.attend_glimmer_packed(&q, &kv, base, &starts, None)?
        };
        // The packing is lossy, so FP64 sums the keys and values that the codes stand for.
        let tiles = (0..keys).step_by(PROMPT_KV_TILE);
        let tiles = tiles.map(|at| kv.decode_tile(at..keys.min(at + PROMPT_KV_TILE)));
        let (ks, vs): (Vec<_>, Vec<_>) = tiles.collect::<Result<Vec<_>>>()?.into_iter().unzip();
        let (k, v) = (Tensor::cat(&ks, 2)?, Tensor::cat(&vs, 2)?);
        check("packed Q4 K/V", None, [&k, &v], out)?;
    }
    Ok(())
}

/// Both W4A8 modes at the length of the step check's long case and past the wrap of a local layer.
#[test]
#[ignore = "CUDA compute: run by the validation workflow, not CI"]
fn glimmer_attention_keeps_fp32_sums_on_cuda() -> Result<()> {
    let device = crate::device::new_cuda_for_test()?;
    for peak in [1., 8.] {
        compare(&device, 17_161, GLIMMER_BLOCK, peak)?;
    }

    #[cfg(feature = "model-inference-proof")]
    println!("\nMODEL_INFERENCE_BODY_COMPLETED models::llama::tests::glimmer_fp64::glimmer_attention_keeps_fp32_sums_on_cuda");
    Ok(())
}
